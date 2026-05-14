"""
ConvNeXt-style U-Net backbone with 4 ConvLSTM encoder stages, ASPP bottleneck,
SE channel attention, and ConvNeXt-lite decoder. End-to-end depth path identical
in interface to ``E2DepthConvLSTMUNet`` (`is_end_to_end_depth=True`,
``forward_depth_and_states(x, prev_states) -> ({"depth_1": sigmoid}, states)``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from data.utils.types import LstmStates
from models.backbone.base import BaseDetector
from models.backbone.rnn import DWSConvLSTM2d, StandardConvLSTM2d


def _ln_2d(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, channels, eps=1e-6)


def _build_convlstm(
    encoder_lstm_type: str,
    dim: int,
    lstm_cfg: Dict[str, Any],
    T_max_chrono_init: Optional[int],
) -> nn.Module:
    drop = lstm_cfg.get("drop_cell_update", 0.0)
    if encoder_lstm_type == "stand_convlstm":
        return StandardConvLSTM2d(
            dim=dim,
            cell_update_dropout=drop,
            T_max_chrono_init=T_max_chrono_init,
        )
    if encoder_lstm_type == "dws_convlstm":
        return DWSConvLSTM2d(
            dim=dim,
            dws_conv=lstm_cfg.get("dws_conv", True),
            dws_conv_only_hidden=lstm_cfg.get("dws_conv_only_hidden", True),
            dws_conv_kernel_size=lstm_cfg.get("dws_conv_kernel_size", 3),
            cell_update_dropout=drop,
            T_max_chrono_init=T_max_chrono_init,
        )
    raise ValueError(
        "encoder_lstm_type must be 'stand_convlstm' or 'dws_convlstm', "
        f"got {encoder_lstm_type!r}"
    )


class ConvNeXtBlock(nn.Module):
    """Standard ConvNeXt block: DW7x7 -> LN -> PW(C->expansion*C) -> GELU -> PW(->C) -> residual."""

    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = _ln_2d(dim)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: th.Tensor) -> th.Tensor:
        y = self.dwconv(x)
        y = self.norm(y)
        y = self.pw1(y)
        y = self.act(y)
        y = self.pw2(y)
        return x + y


class ConvNeXtBlockLite(nn.Module):
    """Decoder ConvNeXt-lite (matches user's D2 spec):
    DW7x7 -> LN -> GELU -> PW(C->2C) -> GELU -> PW(2C->C) -> LN -> residual.
    """

    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm1 = _ln_2d(dim)
        self.act1 = nn.GELU()
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act2 = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.norm2 = _ln_2d(dim)

    def forward(self, x: th.Tensor) -> th.Tensor:
        y = self.dwconv(x)
        y = self.norm1(y)
        y = self.act1(y)
        y = self.pw1(y)
        y = self.act2(y)
        y = self.pw2(y)
        y = self.norm2(y)
        return x + y


class SEBlock(nn.Module):
    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: th.Tensor) -> th.Tensor:
        s = F.adaptive_avg_pool2d(x, 1)
        s = self.fc1(s)
        s = self.act(s)
        s = self.fc2(s)
        s = th.sigmoid(s)
        return x * s


class ASPP(nn.Module):
    """ASPP with rates (1, 3, 5) + global-pool branch, fused via 1x1 conv."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        rates: Tuple[int, ...] = (1, 3, 5),
        use_global: bool = True,
    ):
        super().__init__()
        self.use_global = use_global
        branches: List[nn.Module] = []
        for r in rates:
            if r == 1:
                conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
            else:
                conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=r, dilation=r)
            branches.append(nn.Sequential(conv, _ln_2d(out_ch), nn.GELU()))
        self.branches = nn.ModuleList(branches)
        n_branches = len(rates)
        if use_global:
            self.global_branch = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1),
                _ln_2d(out_ch),
                nn.GELU(),
            )
            n_branches += 1
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch * n_branches, out_ch, kernel_size=1),
            _ln_2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        feats = [b(x) for b in self.branches]
        if self.use_global:
            g = F.adaptive_avg_pool2d(x, 1)
            g = self.global_branch(g)
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
            feats.append(g)
        y = th.cat(feats, dim=1)
        return self.fuse(y)


class _EncoderStage(nn.Module):
    """DownConv 3x3 stride2 -> N x ConvNeXtBlock -> SE -> ConvLSTM."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        n_blocks: int,
        convnext_expansion: int,
        se_reduction: int,
        encoder_lstm_type: str,
        lstm_cfg: Dict[str, Any],
        T_max_chrono_init: Optional[int],
    ):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.down_norm = _ln_2d(out_ch)
        self.blocks = nn.Sequential(
            *[ConvNeXtBlock(out_ch, expansion=convnext_expansion) for _ in range(n_blocks)]
        )
        self.se = SEBlock(out_ch, reduction=se_reduction)
        self.lstm = _build_convlstm(encoder_lstm_type, out_ch, lstm_cfg, T_max_chrono_init)

    def forward(
        self,
        x: th.Tensor,
        prev_state: Optional[Tuple[th.Tensor, th.Tensor]],
    ) -> Tuple[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        y = self.down(x)
        y = self.down_norm(y)
        y = self.blocks(y)
        y = self.se(y)
        h_t, c_t = self.lstm(y, prev_state)
        return h_t, (h_t, c_t)


class _DecoderStage(nn.Module):
    """add skip -> bilinear x2 -> 1x1 to out_ch -> ConvNeXtBlockLite."""

    def __init__(self, in_ch: int, out_ch: int, decoder_expansion: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.block = ConvNeXtBlockLite(out_ch, expansion=decoder_expansion)

    def forward(self, x: th.Tensor, skip: th.Tensor) -> th.Tensor:
        y = x + skip
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.proj(y)
        y = self.block(y)
        return y


class ConvNeXtConvLSTMUNet(BaseDetector):
    """4-stage ConvNeXt + ConvLSTM U-Net for end-to-end event-based depth.

    Marks itself for DepthEstimator via ``is_end_to_end_depth=True``.
    Use ``forward_depth_and_states(x, prev_states)`` for predictions + recurrent state.
    Recurrent states are a length-4 list of (h_t, c_t) tuples (one per encoder ConvLSTM).
    """

    is_end_to_end_depth = True

    def __init__(self, mdl_config: Dict[str, Any]):
        super().__init__()
        self.in_channels = int(mdl_config["input_channels"])
        encoder_lstm_type = str(mdl_config.get("encoder_lstm_type", "stand_convlstm"))

        lstm_cfg = mdl_config.get("encoder_lstm", {}) or {}
        if not isinstance(lstm_cfg, dict):
            lstm_cfg = {}

        t_raw = mdl_config.get("T_max_chrono_init_encoder", [4, 8, 16, 32])
        if isinstance(t_raw, (list, tuple)) and len(t_raw) >= 4:
            t_vals = tuple(t_raw[:4])
        else:
            t_vals = (4, 8, 16, 32)

        encoder_depths = mdl_config.get("encoder_depths", [2, 2, 3, 3])
        if not (isinstance(encoder_depths, (list, tuple)) and len(encoder_depths) >= 4):
            encoder_depths = [2, 2, 3, 3]
        encoder_depths = [int(v) for v in encoder_depths[:4]]

        bottleneck_depth = int(mdl_config.get("bottleneck_depth", 2))
        convnext_expansion = int(mdl_config.get("convnext_expansion", 4))
        decoder_expansion = int(mdl_config.get("decoder_expansion", 2))
        se_reduction = int(mdl_config.get("se_reduction", 8))
        aspp_rates_cfg = mdl_config.get("aspp_rates", [1, 3, 5])
        aspp_rates = tuple(int(v) for v in aspp_rates_cfg)
        aspp_use_global = bool(mdl_config.get("aspp_use_global", True))

        # Channel plan (kept fixed; matches add-skip alignment with decoder).
        c_stem = 32
        c_e = (64, 128, 256, 512)
        c_d = (256, 128, 64, 32)  # outputs of D0..D3

        # --- Stem: Conv 7x7 stride1 -> LN -> GELU ---
        self.stem_conv = nn.Conv2d(self.in_channels, c_stem, kernel_size=7, stride=1, padding=3)
        self.stem_norm = _ln_2d(c_stem)
        self.stem_act = nn.GELU()

        # --- Encoder ---
        self.enc0 = _EncoderStage(
            in_ch=c_stem, out_ch=c_e[0], n_blocks=encoder_depths[0],
            convnext_expansion=convnext_expansion, se_reduction=se_reduction,
            encoder_lstm_type=encoder_lstm_type, lstm_cfg=lstm_cfg,
            T_max_chrono_init=t_vals[0],
        )
        self.enc1 = _EncoderStage(
            in_ch=c_e[0], out_ch=c_e[1], n_blocks=encoder_depths[1],
            convnext_expansion=convnext_expansion, se_reduction=se_reduction,
            encoder_lstm_type=encoder_lstm_type, lstm_cfg=lstm_cfg,
            T_max_chrono_init=t_vals[1],
        )
        self.enc2 = _EncoderStage(
            in_ch=c_e[1], out_ch=c_e[2], n_blocks=encoder_depths[2],
            convnext_expansion=convnext_expansion, se_reduction=se_reduction,
            encoder_lstm_type=encoder_lstm_type, lstm_cfg=lstm_cfg,
            T_max_chrono_init=t_vals[2],
        )
        self.enc3 = _EncoderStage(
            in_ch=c_e[2], out_ch=c_e[3], n_blocks=encoder_depths[3],
            convnext_expansion=convnext_expansion, se_reduction=se_reduction,
            encoder_lstm_type=encoder_lstm_type, lstm_cfg=lstm_cfg,
            T_max_chrono_init=t_vals[3],
        )

        # --- Bottleneck: ASPP + N x ConvNeXtBlock ---
        self.aspp = ASPP(
            in_ch=c_e[3], out_ch=c_e[3], rates=aspp_rates, use_global=aspp_use_global,
        )
        self.bot_blocks = nn.Sequential(
            *[ConvNeXtBlock(c_e[3], expansion=convnext_expansion) for _ in range(bottleneck_depth)]
        )

        # --- Decoder ---
        # D0: in c_e[3]=512 (after add with e3 skip), upsample, 1x1 -> 256
        self.dec0 = _DecoderStage(in_ch=c_e[3], out_ch=c_d[0], decoder_expansion=decoder_expansion)
        # D1: in c_e[2]=256, upsample, 1x1 -> 128
        self.dec1 = _DecoderStage(in_ch=c_e[2], out_ch=c_d[1], decoder_expansion=decoder_expansion)
        # D2: in c_e[1]=128, upsample, 1x1 -> 64
        self.dec2 = _DecoderStage(in_ch=c_e[1], out_ch=c_d[2], decoder_expansion=decoder_expansion)
        # D3: in c_e[0]=64, upsample, 1x1 -> 32
        self.dec3 = _DecoderStage(in_ch=c_e[0], out_ch=c_d[3], decoder_expansion=decoder_expansion)

        # --- Prediction head ---
        self.pred_conv1 = nn.Conv2d(c_stem, c_stem, kernel_size=3, padding=1)
        self.pred_act = nn.ReLU(inplace=True)
        self.pred_conv2 = nn.Conv2d(c_stem, 1, kernel_size=1)

    def get_stage_dims(self, stages: Tuple[int, ...]):  # noqa: ARG002
        raise NotImplementedError("ConvNeXtConvLSTMUNet does not expose FPN stages")

    def get_strides(self, stages: Tuple[int, ...]):  # noqa: ARG002
        raise NotImplementedError("ConvNeXtConvLSTMUNet does not expose FPN stages")

    def forward(
        self,
        x: th.Tensor,
        prev_states: Optional[LstmStates] = None,
        token_mask: Optional[th.Tensor] = None,
    ):
        """Interface shim; DepthEstimator uses ``forward_depth_and_states`` directly."""
        _, states = self.forward_depth_and_states(x, prev_states)
        return {}, states

    def forward_depth_and_states(
        self,
        x: th.Tensor,
        prev_states: Optional[LstmStates] = None,
    ) -> Tuple[Dict[str, th.Tensor], LstmStates]:
        if prev_states is None:
            prev_list: List[Any] = [None, None, None, None]
        else:
            prev_list = list(prev_states)
            while len(prev_list) < 4:
                prev_list.append(None)

        def _unpack(s):
            if s is None or len(s) < 2:
                return None
            return (s[0], s[1])

        # Stem
        h0 = self.stem_act(self.stem_norm(self.stem_conv(x)))

        # Encoder
        e0_out, state0 = self.enc0(h0, _unpack(prev_list[0]))
        e1_out, state1 = self.enc1(e0_out, _unpack(prev_list[1]))
        e2_out, state2 = self.enc2(e1_out, _unpack(prev_list[2]))
        e3_out, state3 = self.enc3(e2_out, _unpack(prev_list[3]))

        # Bottleneck
        b = self.aspp(e3_out)
        b = self.bot_blocks(b)

        # Decoder (add skip -> upsample -> 1x1 -> ConvNeXt-lite)
        d0 = self.dec0(b, e3_out)         # -> 32x42, 256
        d1 = self.dec1(d0, e2_out)        # -> 64x84, 128
        d2 = self.dec2(d1, e1_out)        # -> 128x168, 64
        d3 = self.dec3(d2, e0_out)        # -> 256x336, 32

        # Prediction (skip-add stem)
        x_out = d3 + h0
        x_out = self.pred_conv1(x_out)
        x_out = self.pred_act(x_out)
        x_out = self.pred_conv2(x_out)
        depth_1 = th.sigmoid(x_out)

        predictions = {"depth_1": depth_1}
        new_states = (state0, state1, state2, state3)
        return predictions, new_states
