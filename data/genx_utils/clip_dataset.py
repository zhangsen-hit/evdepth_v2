"""
Clip-based depth dataset support for /home/zs/dataset-2.

Expected layout:
  root/{train,val,test}/{scene}/events/{clip}/*.npy
  root/{train,val,test}/{scene}/depth/{clip}/*.npy

Each clip is treated as one sequence sample. No timestamp or stride based windowing
is applied.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from data.genx_utils.labels import SparselyBatchedObjectLabels
from data.genx_utils.liosam_sequence import center_crop_tensor_2d, normalize_events_nonzero_channels
from data.utils.augmentor import SpatialAugmentorPatchCrop
from data.utils.types import DataType, DatasetMode, LoaderDataDictGenX


@dataclass(frozen=True)
class ClipSample:
    scene: str
    clip: str
    event_paths: Tuple[Path, ...]
    depth_paths: Tuple[Path, ...]


def _split_name(dataset_mode: DatasetMode) -> str:
    if dataset_mode == DatasetMode.TRAIN:
        return "train"
    if dataset_mode == DatasetMode.VALIDATION:
        return "val"
    if dataset_mode == DatasetMode.TESTING:
        return "test"
    raise NotImplementedError


def _discover_clip_samples(
    root: Path,
    dataset_mode: DatasetMode,
    sequence_length: int,
) -> List[ClipSample]:
    split_path = root / _split_name(dataset_mode)
    assert split_path.is_dir(), f"Dataset split directory not found: {split_path}"

    samples: List[ClipSample] = []
    for scene_path in sorted(p for p in split_path.iterdir() if p.is_dir()):
        events_root = scene_path / "events"
        depth_root = scene_path / "depth"
        if not events_root.is_dir() or not depth_root.is_dir():
            continue

        for event_clip_path in sorted(p for p in events_root.iterdir() if p.is_dir()):
            depth_clip_path = depth_root / event_clip_path.name
            if not depth_clip_path.is_dir():
                raise FileNotFoundError(f"Missing matching depth clip: {depth_clip_path}")

            event_paths = tuple(sorted(event_clip_path.glob("*.npy")))
            depth_paths = tuple(sorted(depth_clip_path.glob("*.npy")))
            if len(event_paths) != sequence_length or len(depth_paths) != sequence_length:
                continue

            event_stems = [p.stem for p in event_paths]
            depth_stems = [p.stem for p in depth_paths]
            if event_stems != depth_stems:
                raise RuntimeError(
                    f"Mismatched event/depth frame names in {scene_path.name}/{event_clip_path.name}"
                )

            samples.append(
                ClipSample(
                    scene=scene_path.name,
                    clip=event_clip_path.name,
                    event_paths=event_paths,
                    depth_paths=depth_paths,
                )
            )
    return samples


def _load_event(path: Path) -> torch.Tensor:
    ev = np.load(str(path), allow_pickle=False)
    ev_t = torch.from_numpy(np.asarray(ev)).float()
    if ev_t.dim() == 2:
        ev_t = ev_t.unsqueeze(0)
    elif ev_t.dim() == 3 and ev_t.shape[-1] in (1, 2) and ev_t.shape[0] not in (1, 2):
        ev_t = ev_t.permute(2, 0, 1).contiguous()
    if ev_t.dim() != 3:
        raise RuntimeError(f"Event tensor must be CHW/HW/HWC, got {tuple(ev_t.shape)} from {path}")
    return ev_t


def _load_depth_and_mask(
    path: Path,
    min_depth: float,
    max_depth: float,
    convert_to_log: bool,
    depth_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    depth_np = np.asarray(np.load(str(path), allow_pickle=False), dtype=np.float32) * float(depth_scale)
    if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
        depth_np = depth_np[..., 0]
    if depth_np.ndim == 3 and depth_np.shape[0] == 1:
        depth_np = depth_np[0]
    if depth_np.ndim != 2:
        raise RuntimeError(f"Depth tensor must be HW or single-channel, got {depth_np.shape} from {path}")

    finite = np.isfinite(depth_np)
    depth_safe = np.where(finite, np.clip(depth_np, min_depth, max_depth), max_depth)
    depth_t = torch.from_numpy(depth_safe).float().unsqueeze(0)
    mask_t = (
        torch.from_numpy(finite).bool()
        & (depth_t[0] > min_depth)
        & (depth_t[0] < max_depth)
    ).unsqueeze(0)
    if convert_to_log:
        depth_t = torch.log(depth_t)
    return depth_t, mask_t


class ClipSequenceDataset(Dataset):
    def __init__(
        self,
        samples: List[ClipSample],
        sequence_length: int,
        min_depth: float,
        max_depth: float,
        convert_depth_to_log: bool = True,
        depth_scale: float = 1.0,
        center_crop_hw: Optional[Tuple[int, int]] = None,
        normalize_events_nonzero: bool = False,
        augmentor: Optional[SpatialAugmentorPatchCrop] = None,
    ):
        self.samples = samples
        self.seq_len = int(sequence_length)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.convert_depth_to_log = bool(convert_depth_to_log)
        self.depth_scale = float(depth_scale)
        self.center_crop_hw = (
            tuple(int(x) for x in center_crop_hw) if center_crop_hw is not None else None
        )
        self.normalize_events_nonzero = bool(normalize_events_nonzero)
        self.augmentor = augmentor
        self._only_load_labels = False
        self._padding_representation: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def padding_representation(self) -> torch.Tensor:
        if self._padding_representation is None:
            assert len(self.samples) > 0
            ev_t = torch.zeros_like(_load_event(self.samples[0].event_paths[0]))
            if self.center_crop_hw is not None:
                ev_t = center_crop_tensor_2d(ev_t, *self.center_crop_hw)
            if self.augmentor is not None:
                ev_t = center_crop_tensor_2d(ev_t, self.augmentor.crop_h, self.augmentor.crop_w)
            self._padding_representation = ev_t
        return self._padding_representation

    def get_fully_padded_sample(self) -> LoaderDataDictGenX:
        ev_repr = [self.padding_representation] * self.seq_len
        d = self.padding_representation
        depth_placeholder = torch.zeros(1, d.shape[-2], d.shape[-1], dtype=torch.float32)
        mask_placeholder = torch.zeros_like(depth_placeholder, dtype=torch.bool)
        return {
            DataType.EV_REPR: ev_repr,
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels([None] * self.seq_len),
            DataType.IS_FIRST_SAMPLE: False,
            DataType.IS_PADDED_MASK: [True] * self.seq_len,
            DataType.DEPTH: [depth_placeholder] * self.seq_len,
            DataType.DEPTH_MASK: [mask_placeholder] * self.seq_len,
        }

    def __getitem__(self, index: int) -> LoaderDataDictGenX:
        sample = self.samples[index]
        ev_repr = []
        depths = []
        masks = []

        for event_path, depth_path in zip(sample.event_paths, sample.depth_paths):
            ev_t = _load_event(event_path)
            depth_t, mask_t = _load_depth_and_mask(
                depth_path,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
                convert_to_log=self.convert_depth_to_log,
                depth_scale=self.depth_scale,
            )

            if self.center_crop_hw is not None:
                ev_t = center_crop_tensor_2d(ev_t, *self.center_crop_hw)
                depth_t = center_crop_tensor_2d(depth_t, *self.center_crop_hw)
                mask_t = center_crop_tensor_2d(mask_t, *self.center_crop_hw)
            if self.normalize_events_nonzero:
                ev_t = normalize_events_nonzero_channels(ev_t)

            ev_repr.append(ev_t)
            depths.append(depth_t)
            masks.append(mask_t)

        out = {
            DataType.EV_REPR: ev_repr,
            DataType.OBJLABELS_SEQ: SparselyBatchedObjectLabels([None] * self.seq_len),
            DataType.IS_FIRST_SAMPLE: True,
            DataType.IS_PADDED_MASK: [False] * self.seq_len,
            DataType.DEPTH: depths,
            DataType.DEPTH_MASK: masks,
        }
        if self.augmentor is not None:
            out = self.augmentor(out)
        return out

    def only_load_labels(self):
        self._only_load_labels = True

    def load_everything(self):
        self._only_load_labels = False

    def is_only_loading_labels(self) -> bool:
        return self._only_load_labels


def _build_patch_crop_augmentor(
    dataset_config: Dict[str, Any],
    training: bool,
) -> Optional[SpatialAugmentorPatchCrop]:
    crop_hw = dataset_config.get("patch_crop_hw", None)
    if crop_hw is None:
        return None
    augm_cfg = dataset_config.get("data_augmentation", {})
    h_flip_prob = 0.5
    if isinstance(augm_cfg, dict):
        sub = augm_cfg.get("random") if training else None
        if not isinstance(sub, dict):
            sub = augm_cfg.get("stream") if isinstance(augm_cfg.get("stream"), dict) else {}
        if isinstance(sub, dict):
            h_flip_prob = float(sub.get("prob_hflip", 0.5))
    return SpatialAugmentorPatchCrop(
        crop_hw=tuple(int(x) for x in crop_hw),
        training=training,
        h_flip_prob=h_flip_prob,
    )


def _clip_dataset_kwargs(
    dataset_mode: DatasetMode,
    dataset_config: Dict[str, Any],
) -> Dict[str, Any]:
    depth_range = dataset_config.get("depth_range", {})
    center_crop_hw = dataset_config.get("center_crop_hw", None)
    if center_crop_hw is not None:
        center_crop_hw = tuple(int(x) for x in center_crop_hw)

    return dict(
        sequence_length=int(dataset_config.get("sequence_length", 20)),
        min_depth=float(depth_range.get("min", 0.1)),
        max_depth=float(depth_range.get("max", 100.0)),
        convert_depth_to_log=True,
        depth_scale=float(dataset_config.get("depth_scale", 1.0)),
        center_crop_hw=center_crop_hw,
        normalize_events_nonzero=bool(dataset_config.get("normalize_events_nonzero", False)),
        augmentor=_build_patch_crop_augmentor(dataset_config, training=dataset_mode == DatasetMode.TRAIN),
    )


def build_clip_dataset(dataset_mode: DatasetMode, dataset_config: Dict[str, Any]) -> ClipSequenceDataset:
    root = Path(dataset_config["path"])
    assert root.is_dir(), f"{root}"

    sequence_length = int(dataset_config.get("sequence_length", 20))
    samples = _discover_clip_samples(root, dataset_mode, sequence_length)
    if not samples:
        raise RuntimeError(
            f"[clip_depth] No {_split_name(dataset_mode)} clips with exactly "
            f"{sequence_length} event/depth frames found under {root}"
        )

    dataset = ClipSequenceDataset(
        samples=samples,
        **_clip_dataset_kwargs(dataset_mode, dataset_config),
    )
    print(f"[clip_depth] {_split_name(dataset_mode)}: {len(dataset)} clips")
    return dataset


def build_clip_datapipes(dataset_mode: DatasetMode, dataset_config: Dict[str, Any]) -> List[ClipSequenceDataset]:
    root = Path(dataset_config["path"])
    assert root.is_dir(), f"{root}"

    sequence_length = int(dataset_config.get("sequence_length", 20))
    samples = _discover_clip_samples(root, dataset_mode, sequence_length)
    if not samples:
        raise RuntimeError(
            f"[clip_depth] No {_split_name(dataset_mode)} clips with exactly "
            f"{sequence_length} event/depth frames found under {root}"
        )

    kwargs = _clip_dataset_kwargs(dataset_mode, dataset_config)
    datapipes = [ClipSequenceDataset(samples=[sample], **kwargs) for sample in samples]
    print(f"[clip_depth] streaming {_split_name(dataset_mode)}: {len(datapipes)} clips")
    return datapipes
