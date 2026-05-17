"""
ConvNeXt-style U-Net backbone with unidirectional Temporal Shift Module (TSM)
inside every residual block. ConvLSTM is fully removed; temporal modelling is
performed by shifting ``1/fold_div`` of the channels from the previous frame
into the current frame at the very start of each block's main (non-residual)
path. ``7/8`` of the channels stay untouched.

The same module supports two execution modes, auto-dispatched by input rank:

* 5D input ``(B, T, C, H, W)``  → *folded* training path. The temporal axis is
  collapsed into the batch dim for every conv, and TSM ops reshape to 5D to
  shift along ``T``. The first frame is zero-padded. Output ``predictions``
  carry the time dim back, ``predictions["depth_1"]`` shape ``(B, T, 1, H, W)``.
  Returned ``new_states`` is always ``None`` (no recurrent state is needed in
  folded mode).

* 4D input ``(B, C, H, W)`` + ``prev_states`` → *stateful* online inference
  path. Each TSM block carries a small ``(B, fold, H, W)`` buffer that holds
  the previous frame's first ``fold`` channels. On the first call (``prev_states
  is None``) the buffers are zero-initialised, matching the folded mode's
  zero-padding for the first frame. Output ``predictions["depth_1"]`` shape
  ``(B, 1, H, W)`` and ``new_states`` follows the same nested structure.

The two modes are mathematically equivalent given the same channel-aligned
weights and a sequence fed frame-by-frame with zero state at t=0.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from data.utils.types import LstmStates
from models.backbone.base import BaseDetector


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _ln_2d(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, channels, eps=1e-6)


# ----------------------------------------------------------------------------
# TSM core
# ----------------------------------------------------------------------------
class TSM2d(nn.Module):
    """Unidirectional channel-time shift on 2D feature maps.

    The shifted slice always lives at channels ``[0 : C // fold_div)``. Folded
    mode rolls along ``T`` (zero-pad t=0); stateful mode reads the slice from
    the previous step's buffer (zeros on the first call) and emits the current
    step's slice as the new buffer. Channels ``[C // fold_div : C)`` are
    untouched in both modes.
    """

    def __init__(self, fold_div: int = 8):
        super().__init__()
        self.fold_div = int(fold_div)

    # -- folded (training) --
    def forward_folded(self, x: th.Tensor, T: int) -> th.Tensor:
        # x: (B*T, C, H, W) contiguous over time inside the batch dim
        BT, C, H, W = x.shape
        fold = C // self.fold_div
        if fold <= 0 or T <= 1:
            return x
        B = BT // T
        x5 = x.view(B, T, C, H, W)
        # Allocate the output once, then copy slices: 1 alloc + same-size copy
        # for the un-shifted part. The shifted slice writes ``T-1`` time slots
        # plus a zeroed t=0 slot, mirroring stateful behaviour at frame 0.
        out5 = th.empty_like(x5)
        out5[:, 0, :fold].zero_()
        out5[:, 1:, :fold] = x5[:, :-1, :fold]
        if fold < C:
            out5[:, :, fold:] = x5[:, :, fold:]
        return out5.view(BT, C, H, W)

    # -- stateful (online inference) --
    def forward_stateful(
        self,
        x: th.Tensor,
        prev_state: Optional[th.Tensor],
    ) -> Tuple[th.Tensor, th.Tensor]:
        # x: (B, C, H, W); prev_state: (B, fold, H, W) or None
        B, C, H, W = x.shape
        fold = C // self.fold_div
        if fold <= 0:
            empty = x.new_zeros((B, 0, H, W))
            return x, empty
        # The "shift-out" slice we hand to the next step is the current frame's
        # first ``fold`` channels (matches the folded mode where ``out[t+1, :fold]
        # = x[t, :fold]``).
        new_state = x[:, :fold]
        out = th.empty_like(x)
        if prev_state is None:
            out[:, :fold].zero_()
        else:
            out[:, :fold] = prev_state
        if fold < C:
            out[:, fold:] = x[:, fold:]
        # Detach is *not* performed here — the per-step graph still needs to
        # back-prop through state if a caller chooses to keep gradients on.
        # RNNStates.save_states_and_detach handles cross-batch isolation.
        return out, new_state.contiguous()


# ----------------------------------------------------------------------------
# ConvNeXt blocks with TSM at the start of the main path
# ----------------------------------------------------------------------------
class TSMConvNeXtBlock(nn.Module):
    """ConvNeXt: TSM -> DW7x7 -> LN -> PW(C->eC) -> GELU -> PW(eC->C) -> residual."""

    def __init__(self, dim: int, expansion: int = 4, fold_div: int = 8):
        super().__init__()
        hidden = dim * expansion
        self.tsm = TSM2d(fold_div=fold_div)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = _ln_2d(dim)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def _main(self, y: th.Tensor) -> th.Tensor:
        y = self.dwconv(y)
        y = self.norm(y)
        y = self.pw1(y)
        y = self.act(y)
        y = self.pw2(y)
        return y

    def forward_folded(self, x: th.Tensor, T: int) -> th.Tensor:
        y = self.tsm.forward_folded(x, T)
        y = self._main(y)
        return x + y

    def forward_stateful(
        self,
        x: th.Tensor,
        prev_state: Optional[th.Tensor],
    ) -> Tuple[th.Tensor, th.Tensor]:
        y, new_state = self.tsm.forward_stateful(x, prev_state)
        y = self._main(y)
        return x + y, new_state


class TSMConvNeXtBlockLite(nn.Module):
    """Decoder ConvNeXt-lite: TSM -> DW7x7 -> LN -> GELU -> PW(C->2C) -> GELU
    -> PW(2C->C) -> LN -> residual.
    """

    def __init__(self, dim: int, expansion: int = 2, fold_div: int = 8):
        super().__init__()
        hidden = dim * expansion
        self.tsm = TSM2d(fold_div=fold_div)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm1 = _ln_2d(dim)
        self.act1 = nn.GELU()
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act2 = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.norm2 = _ln_2d(dim)

    def _main(self, y: th.Tensor) -> th.Tensor:
        y = self.dwconv(y)
        y = self.norm1(y)
        y = self.act1(y)
        y = self.pw1(y)
        y = self.act2(y)
        y = self.pw2(y)
        y = self.norm2(y)
        return y

    def forward_folded(self, x: th.Tensor, T: int) -> th.Tensor:
        y = self.tsm.forward_folded(x, T)
        y = self._main(y)
        return x + y

    def forward_stateful(
        self,
        x: th.Tensor,
        prev_state: Optional[th.Tensor],
    ) -> Tuple[th.Tensor, th.Tensor]:
        y, new_state = self.tsm.forward_stateful(x, prev_state)
        y = self._main(y)
        return x + y, new_state


# ----------------------------------------------------------------------------
# Auxiliary 2D modules (unchanged — purely per-frame)
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
class _EncoderStage(nn.Module):
    """DownConv 3x3 stride2 -> N x TSMConvNeXtBlock -> SE."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        n_blocks: int,
        convnext_expansion: int,
        se_reduction: int,
        fold_div: int,
    ):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.down_norm = _ln_2d(out_ch)
        self.blocks = nn.ModuleList(
            [TSMConvNeXtBlock(out_ch, expansion=convnext_expansion, fold_div=fold_div)
             for _ in range(n_blocks)]
        )
        self.se = SEBlock(out_ch, reduction=se_reduction)

    def forward_folded(self, x: th.Tensor, T: int) -> th.Tensor:
        y = self.down(x)
        y = self.down_norm(y)
        for blk in self.blocks:
            y = blk.forward_folded(y, T)
        y = self.se(y)
        return y

    def forward_stateful(
        self,
        x: th.Tensor,
        prev_states: Optional[List[Optional[th.Tensor]]],
    ) -> Tuple[th.Tensor, List[th.Tensor]]:
        y = self.down(x)
        y = self.down_norm(y)
        new_states: List[th.Tensor] = []
        for i, blk in enumerate(self.blocks):
            ps = prev_states[i] if prev_states is not None and i < len(prev_states) else None
            y, ns = blk.forward_stateful(y, ps)
            new_states.append(ns)
        y = self.se(y)
        return y, new_states


class _DecoderStage(nn.Module):
    """add skip -> bilinear x2 -> 1x1 to out_ch -> TSMConvNeXtBlock.

    Uses the full encoder-style ConvNeXt block (not the lite variant) so the
    decoder carries real reconstruction capacity at high resolution.
    """

    def __init__(self, in_ch: int, out_ch: int, decoder_expansion: int, fold_div: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.block = TSMConvNeXtBlock(out_ch, expansion=decoder_expansion, fold_div=fold_div)

    def forward_folded(self, x: th.Tensor, skip: th.Tensor, T: int) -> th.Tensor:
        y = x + skip
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.proj(y)
        y = self.block.forward_folded(y, T)
        return y

    def forward_stateful(
        self,
        x: th.Tensor,
        skip: th.Tensor,
        prev_state: Optional[th.Tensor],
    ) -> Tuple[th.Tensor, th.Tensor]:
        y = x + skip
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.proj(y)
        y, new_state = self.block.forward_stateful(y, prev_state)
        return y, new_state


# ----------------------------------------------------------------------------
# Backbone
# ----------------------------------------------------------------------------
class ConvNeXtTSMUNet(BaseDetector):
    """4-stage ConvNeXt U-Net with unidirectional TSM in every residual block.

    Forward dispatch by input rank:
      * 5D ``(B, T, C, H, W)`` → folded; returns ``({...}, None)``,
        ``predictions["depth_1"].shape == (B, T, 1, H, W)``.
      * 4D ``(B, C, H, W)``    → stateful; returns ``({...}, new_states)``,
        ``predictions["depth_1"].shape == (B, 1, H, W)``.

    Recurrent state structure (stateful mode), a dict keyed by stage name; each
    value is either a list of per-block ``(B, fold, H, W)`` tensors or a single
    tensor for the one-block decoder stages::

        {
          "enc0": [t0, t1, ...],  "enc1": [...], "enc2": [...], "enc3": [...],
          "bot":  [b0, b1, ...],
          "dec0": t,  "dec1": t,  "dec2": t,  "dec3": t,
        }
    """

    is_end_to_end_depth = True

    # Backwards-compatible alias (config readers / external code may still look
    # this up by the old name during transition).
    def __init__(self, mdl_config: Dict[str, Any]):
        super().__init__()
        self.in_channels = int(mdl_config["input_channels"])

        encoder_depths = mdl_config.get("encoder_depths", [2, 2, 3, 3])
        if not (isinstance(encoder_depths, (list, tuple)) and len(encoder_depths) >= 4):
            encoder_depths = [2, 2, 3, 3]
        encoder_depths = [int(v) for v in encoder_depths[:4]]
        self._encoder_depths = encoder_depths

        bottleneck_depth = int(mdl_config.get("bottleneck_depth", 2))
        self._bottleneck_depth = bottleneck_depth
        convnext_expansion = int(mdl_config.get("convnext_expansion", 4))
        decoder_expansion = int(mdl_config.get("decoder_expansion", 2))
        se_reduction = int(mdl_config.get("se_reduction", 8))
        aspp_rates_cfg = mdl_config.get("aspp_rates", [1, 3, 5])
        aspp_rates = tuple(int(v) for v in aspp_rates_cfg)
        aspp_use_global = bool(mdl_config.get("aspp_use_global", True))

        # TSM hyper-params
        self.fold_div = int(mdl_config.get("tsm_fold_div", 8))

        # Base channel plan (width_mult == 1.0): ~5.8M rebalanced layout, top
        # stage capped at 256 (was 512), decoder widened so dec0 runs at 256
        # with no channel squeeze.
        width_mult = float(mdl_config.get("width_mult", 1.0))

        def _round_ch(base: float, divisor: int = 8) -> int:
            # Scale by width_mult, then snap to a multiple of `divisor` so SE
            # (reduction) and TSM (fold_div) /8 splits stay clean. Never below
            # `divisor`; avoid rounding down >10% (MobileNet-style). At
            # width_mult == 1.0 this returns the base value unchanged.
            v = base * width_mult
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return int(new_v)

        c_stem = _round_ch(32)
        c_e = tuple(_round_ch(c) for c in (64, 128, 256, 256))
        # Skip-add alignment requires c_d == (c_e[2], c_e[1], c_e[0], c_stem);
        # derive it so any width_mult / rounding stays consistent. c_d[0] == c_e[2]
        # keeps dec0's 1x1 proj a no-channel-change projection.
        c_d = (c_e[2], c_e[1], c_e[0], c_stem)  # outputs of D0..D3

        # --- Stem: Conv 7x7 stride1 -> LN -> GELU ---
        self.stem_conv = nn.Conv2d(self.in_channels, c_stem, kernel_size=7, stride=1, padding=3)
        self.stem_norm = _ln_2d(c_stem)
        self.stem_act = nn.GELU()

        # --- Encoder ---
        self.enc0 = _EncoderStage(c_stem, c_e[0], encoder_depths[0],
                                  convnext_expansion, se_reduction, self.fold_div)
        self.enc1 = _EncoderStage(c_e[0], c_e[1], encoder_depths[1],
                                  convnext_expansion, se_reduction, self.fold_div)
        self.enc2 = _EncoderStage(c_e[1], c_e[2], encoder_depths[2],
                                  convnext_expansion, se_reduction, self.fold_div)
        self.enc3 = _EncoderStage(c_e[2], c_e[3], encoder_depths[3],
                                  convnext_expansion, se_reduction, self.fold_div)

        # --- Bottleneck: ASPP + N x TSMConvNeXtBlock ---
        self.aspp = ASPP(in_ch=c_e[3], out_ch=c_e[3], rates=aspp_rates, use_global=aspp_use_global)
        self.bot_blocks = nn.ModuleList(
            [TSMConvNeXtBlock(c_e[3], expansion=convnext_expansion, fold_div=self.fold_div)
             for _ in range(bottleneck_depth)]
        )

        # --- Decoder ---
        self.dec0 = _DecoderStage(c_e[3], c_d[0], decoder_expansion, self.fold_div)
        self.dec1 = _DecoderStage(c_e[2], c_d[1], decoder_expansion, self.fold_div)
        self.dec2 = _DecoderStage(c_e[1], c_d[2], decoder_expansion, self.fold_div)
        self.dec3 = _DecoderStage(c_e[0], c_d[3], decoder_expansion, self.fold_div)

        # --- Prediction head ---
        self.pred_conv1 = nn.Conv2d(c_stem, c_stem, kernel_size=3, padding=1)
        self.pred_act = nn.ReLU(inplace=True)
        self.pred_conv2 = nn.Conv2d(c_stem, 1, kernel_size=1)

    def get_stage_dims(self, stages: Tuple[int, ...]):  # noqa: ARG002
        raise NotImplementedError("ConvNeXtTSMUNet does not expose FPN stages")

    def get_strides(self, stages: Tuple[int, ...]):  # noqa: ARG002
        raise NotImplementedError("ConvNeXtTSMUNet does not expose FPN stages")

    # -- Public API (DepthEstimator only uses forward_depth_and_states) --
    def forward(
        self,
        x: th.Tensor,
        prev_states: Optional[LstmStates] = None,
        token_mask: Optional[th.Tensor] = None,
    ):
        _, states = self.forward_depth_and_states(x, prev_states)
        return {}, states

    def forward_depth_and_states(
        self,
        x: th.Tensor,
        prev_states: Optional[LstmStates] = None,
    ) -> Tuple[Dict[str, th.Tensor], Optional[Any]]:
        if x.dim() == 5:
            return self._forward_folded(x)
        if x.dim() == 4:
            return self._forward_stateful(x, prev_states)
        raise ValueError(
            f"ConvNeXtTSMUNet expects 4D (online) or 5D (folded) input, got dim={x.dim()}"
        )

    # ------------------------------------------------------------------
    # Folded training path
    # ------------------------------------------------------------------
    def _forward_folded(self, x: th.Tensor) -> Tuple[Dict[str, th.Tensor], None]:
        B, T, C, H, W = x.shape
        # Flatten time into batch for all 2D ops; TSM ops re-fold internally.
        x_bt = x.reshape(B * T, C, H, W)

        h0 = self.stem_act(self.stem_norm(self.stem_conv(x_bt)))

        e0 = self.enc0.forward_folded(h0, T)
        e1 = self.enc1.forward_folded(e0, T)
        e2 = self.enc2.forward_folded(e1, T)
        e3 = self.enc3.forward_folded(e2, T)

        b = self.aspp(e3)
        for blk in self.bot_blocks:
            b = blk.forward_folded(b, T)

        d0 = self.dec0.forward_folded(b, e3, T)
        d1 = self.dec1.forward_folded(d0, e2, T)
        d2 = self.dec2.forward_folded(d1, e1, T)
        d3 = self.dec3.forward_folded(d2, e0, T)

        x_out = d3 + h0
        x_out = self.pred_conv1(x_out)
        x_out = self.pred_act(x_out)
        x_out = self.pred_conv2(x_out)
        depth_1 = th.sigmoid(x_out)  # (B*T, 1, H, W)

        depth_1 = depth_1.view(B, T, *depth_1.shape[1:])
        return {"depth_1": depth_1}, None

    # ------------------------------------------------------------------
    # Stateful online inference path
    # ------------------------------------------------------------------
    @staticmethod
    def _get(state_dict: Optional[Dict[str, Any]], key: str) -> Any:
        if state_dict is None:
            return None
        return state_dict.get(key)

    def _forward_stateful(
        self,
        x: th.Tensor,
        prev_states: Optional[Any],
    ) -> Tuple[Dict[str, th.Tensor], Dict[str, Any]]:
        # Accept either a dict (the canonical new format) or anything falsy.
        prev: Optional[Dict[str, Any]] = (
            prev_states if isinstance(prev_states, dict) else None
        )

        h0 = self.stem_act(self.stem_norm(self.stem_conv(x)))

        e0, s_e0 = self.enc0.forward_stateful(h0, self._get(prev, "enc0"))
        e1, s_e1 = self.enc1.forward_stateful(e0, self._get(prev, "enc1"))
        e2, s_e2 = self.enc2.forward_stateful(e1, self._get(prev, "enc2"))
        e3, s_e3 = self.enc3.forward_stateful(e2, self._get(prev, "enc3"))

        b = self.aspp(e3)
        prev_bot = self._get(prev, "bot")
        s_bot: List[th.Tensor] = []
        for i, blk in enumerate(self.bot_blocks):
            ps = prev_bot[i] if prev_bot is not None and i < len(prev_bot) else None
            b, ns = blk.forward_stateful(b, ps)
            s_bot.append(ns)

        d0, s_d0 = self.dec0.forward_stateful(b, e3, self._get(prev, "dec0"))
        d1, s_d1 = self.dec1.forward_stateful(d0, e2, self._get(prev, "dec1"))
        d2, s_d2 = self.dec2.forward_stateful(d1, e1, self._get(prev, "dec2"))
        d3, s_d3 = self.dec3.forward_stateful(d2, e0, self._get(prev, "dec3"))

        x_out = d3 + h0
        x_out = self.pred_conv1(x_out)
        x_out = self.pred_act(x_out)
        x_out = self.pred_conv2(x_out)
        depth_1 = th.sigmoid(x_out)

        new_states: Dict[str, Any] = {
            "enc0": s_e0, "enc1": s_e1, "enc2": s_e2, "enc3": s_e3,
            "bot": s_bot,
            "dec0": s_d0, "dec1": s_d1, "dec2": s_d2, "dec3": s_d3,
        }
        return {"depth_1": depth_1}, new_states


# Backwards-compatible alias so older configs still using the old name keep
# working without touching the registry.
ConvNeXtConvLSTMUNet = ConvNeXtTSMUNet
