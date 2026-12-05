"""Reproducible HMDB51 skeleton sequence extraction and video-disjoint split builder."""

from __future__ import annotations

import json
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.features.temporal import normalize_raw_coco17_sequence
from src.pose.schema import CANONICAL_JOINT_ORDER

# Verified numeric labels in OpenMMLab MMAction2 hmdb51_2d.pkl
HMDB51_TARGET_LABELS: dict[int, tuple[str, str]] = {
    49: ("walking", "walk"),
    32: ("running", "run"),
    19: ("jumping", "jump"),
    50: ("waving", "wave"),
}

TARGET_CLASS_NAMES: tuple[str, ...] = ("walking", "running", "jumping", "waving")

# Symmetric joint pairs for horizontal mirror augmentation
_FLIP_SWAP_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (
        CANONICAL_JOINT_ORDER.index(f"left_{part}"),
        CANONICAL_JOINT_ORDER.index(f"right_{part}"),
    )
    for part in ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")
)


def extract_source_video_group(frame_dir: str, action_token: str) -> str:
    """Extract source movie/video group ID from HMDB51 clip name to prevent leakage."""
    marker = f"_{action_token}_"
    if marker in frame_dir:
        return frame_dir.split(marker, 1)[0]
    return frame_dir


def _select_primary_actor_index(keypoint_score: np.ndarray) -> int:
    """Select the person track index M with highest cumulative pose confidence."""
    # keypoint_score: (M, T, V)
    if keypoint_score.shape[0] <= 1:
        return 0
    actor_scores = keypoint_score.sum(axis=(1, 2))
    return int(np.argmax(actor_scores))


def _sample_window_starts(total_frames: int, window_size: int, stride: int, *, eval_mode: bool) -> list[int]:
    if total_frames <= window_size:
        return [0]
    if eval_mode:
        # Up to 3 evenly spaced windows per clip for deterministic clip-level eval
        max_start = total_frames - window_size
        if max_start <= 4:
            return [0]
        return sorted({0, max_start // 2, max_start})
    starts = list(range(0, total_frames - window_size + 1, max(1, stride)))
    if starts[-1] != total_frames - window_size:
        starts.append(total_frames - window_size)
    return starts


def prepare_hmdb51_subset(
    pkl_path: Path,
    output_dir: Path,
    *,
    split_id: int = 1,
    window_size: int = 30,
    train_stride: int = 15,
    val_ratio: float = 0.2,
    min_keypoint_confidence: float = 0.3,
    min_valid_frames: int = 8,
    seed: int = 42,
) -> Path:
    """Extract video-disjoint train/val/test skeleton sequences from hmdb51_2d.pkl."""
    pkl_file = Path(pkl_path)
    if not pkl_file.is_file():
        raise FileNotFoundError(f"HMDB51 skeleton pickle not found at: {pkl_file}")

    with pkl_file.open("rb") as f:
        raw_data = pickle.load(f)

    train_key = f"train{split_id}"
    test_key = f"test{split_id}"
    train_clip_ids = set(raw_data["split"][train_key])
    test_clip_ids = set(raw_data["split"][test_key])

    class_to_idx = {name: i for i, name in enumerate(TARGET_CLASS_NAMES)}

    # Gather candidate annotations in train1 and test1
    train1_by_class_group: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: defaultdict(list) for c in TARGET_CLASS_NAMES
    }
    test_records: list[dict[str, Any]] = []

    for ann in raw_data["annotations"]:
        lbl = int(ann["label"])
        if lbl not in HMDB51_TARGET_LABELS:
            continue
        class_name, action_token = HMDB51_TARGET_LABELS[lbl]
        clip_id = str(ann["frame_dir"])
        group_id = extract_source_video_group(clip_id, action_token)
        rec = {
            "clip_id": clip_id,
            "group_id": f"{class_name}::{group_id}",
            "class_name": class_name,
            "class_idx": class_to_idx[class_name],
            "keypoint": ann["keypoint"],
            "keypoint_score": ann["keypoint_score"],
        }
        if clip_id in train_clip_ids:
            train1_by_class_group[class_name][rec["group_id"]].append(rec)
        elif clip_id in test_clip_ids:
            test_records.append(rec)

    # Partition train1 into video-disjoint train and val by source video group
    rng = random.Random(seed)
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    train_groups: set[str] = set()
    val_groups: set[str] = set()

    for class_name in TARGET_CLASS_NAMES:
        groups_dict = train1_by_class_group[class_name]
        group_names = sorted(groups_dict.keys())
        rng.shuffle(group_names)

        total_clips_cls = sum(len(v) for v in groups_dict.values())
        target_val_clips = max(1, int(round(total_clips_cls * val_ratio)))
        val_count = 0

        for idx, g_name in enumerate(group_names):
            clips = groups_dict[g_name]
            # Keep at least one group in train
            remaining_groups = len(group_names) - idx - 1
            if val_count < target_val_clips and (remaining_groups >= 1 or len(train_records) > 0):
                val_records.extend(clips)
                val_groups.add(g_name)
                val_count += len(clips)
            else:
                train_records.extend(clips)
                train_groups.add(g_name)

    assert not (train_groups & val_groups), "Video group leakage between train and val!"
    assert not ({r["clip_id"] for r in train_records} & {r["clip_id"] for r in test_records})
    assert not ({r["clip_id"] for r in val_records} & {r["clip_id"] for r in test_records})

    def _build_split_arrays(
        records: list[dict[str, Any]], *, eval_mode: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seqs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        labels: list[int] = []
        clip_ids: list[str] = []

        for rec in records:
            kpts = np.asarray(rec["keypoint"], dtype=np.float32)
            scores = np.asarray(rec["keypoint_score"], dtype=np.float32)
            if kpts.ndim != 4 or kpts.shape[0] == 0:
                continue
            actor_idx = _select_primary_actor_index(scores)
            actor_xy = kpts[actor_idx]
            actor_sc = scores[actor_idx]
            total_t = actor_xy.shape[0]

            starts = _sample_window_starts(
                total_t, window_size, train_stride, eval_mode=eval_mode
            )
            for start in starts:
                end = min(total_t, start + window_size)
                seq, mask, valid_frames = normalize_raw_coco17_sequence(
                    actor_xy[start:end],
                    actor_sc[start:end],
                    min_keypoint_confidence=min_keypoint_confidence,
                    target_length=window_size,
                )
                if valid_frames < min_valid_frames:
                    continue
                seqs.append(seq)
                masks.append(mask)
                labels.append(rec["class_idx"])
                clip_ids.append(rec["clip_id"])

        if not seqs:
            return (
                np.zeros((0, 5, window_size, 17), dtype=np.float32),
                np.zeros((0, window_size, 17), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=object),
            )
        return (
            np.stack(seqs, axis=0),
            np.stack(masks, axis=0),
            np.asarray(labels, dtype=np.int64),
            np.asarray(clip_ids, dtype=object),
        )

    tr_x, tr_m, tr_y, tr_c = _build_split_arrays(train_records, eval_mode=False)
    va_x, va_m, va_y, va_c = _build_split_arrays(val_records, eval_mode=True)
    te_x, te_m, te_y, te_c = _build_split_arrays(test_records, eval_mode=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"hmdb51_4class_split{split_id}.npz"
    np.savez_compressed(
        npz_path,
        class_names=np.asarray(TARGET_CLASS_NAMES),
        train_x=tr_x,
        train_mask=tr_m,
        train_y=tr_y,
        train_clip_ids=tr_c.astype(str),
        val_x=va_x,
        val_mask=va_m,
        val_y=va_y,
        val_clip_ids=va_c.astype(str),
        test_x=te_x,
        test_mask=te_m,
        test_y=te_y,
        test_clip_ids=te_c.astype(str),
    )

    manifest = {
        "source_dataset": "HMDB51 (MMAction2 2D COCO-17 skeletons)",
        "split_id": split_id,
        "class_names": list(TARGET_CLASS_NAMES),
        "window_size": window_size,
        "train_stride": train_stride,
        "val_ratio": val_ratio,
        "seed": seed,
        "video_disjoint_verified": True,
        "counts": {
            "train_clips": len({str(c) for c in tr_c}),
            "train_windows": int(len(tr_y)),
            "val_clips": len({str(c) for c in va_c}),
            "val_windows": int(len(va_y)),
            "test_clips": len({str(c) for c in te_c}),
            "test_windows": int(len(te_y)),
        },
    }
    (out_dir / f"hmdb51_4class_split{split_id}_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return npz_path


@dataclass(frozen=True)
class LoadedSplit:
    x: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    clip_ids: list[str]
    class_names: list[str]


def load_processed_split(npz_path: Path, split_name: str) -> LoadedSplit:
    data = np.load(npz_path, allow_pickle=False)
    class_names = [str(c) for c in data["class_names"].tolist()]
    return LoadedSplit(
        x=data[f"{split_name}_x"].astype(np.float32),
        mask=data[f"{split_name}_mask"].astype(np.float32),
        y=data[f"{split_name}_y"].astype(np.int64),
        clip_ids=[str(c) for c in data[f"{split_name}_clip_ids"].tolist()],
        class_names=class_names,
    )


class SkeletonSequenceDataset(Dataset):
    """PyTorch Dataset of normalized (5, T, 17) skeleton windows and joint masks."""

    def __init__(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        y: np.ndarray,
        *,
        augment: bool = False,
        jitter_std: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.x = torch.from_numpy(x.astype(np.float32))
        self.mask = torch.from_numpy(mask.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment
        self.jitter_std = jitter_std
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self.x[idx].clone()
        m = self.mask[idx].clone()
        label = self.y[idx]

        if self.augment:
            # Horizontal mirror flip (negate x and dx, swap left/right COCO joints)
            if self._rng.random() < 0.5:
                seq[0] = -seq[0]
                seq[2] = -seq[2]
                for l_idx, r_idx in _FLIP_SWAP_PAIRS:
                    tmp_s = seq[:, :, l_idx].clone()
                    seq[:, :, l_idx] = seq[:, :, r_idx]
                    seq[:, :, r_idx] = tmp_s

                    tmp_m = m[:, l_idx].clone()
                    m[:, l_idx] = m[:, r_idx]
                    m[:, r_idx] = tmp_m

            if self.jitter_std > 0.0:
                noise = torch.from_numpy(
                    self._rng.normal(0.0, self.jitter_std, size=seq[:2].shape).astype(np.float32)
                )
                seq[:2] = (seq[:2] + noise) * m.unsqueeze(0)

        return seq, m, label
