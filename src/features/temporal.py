"""Temporal skeleton sequence normalization, rolling buffers, and resampling utilities."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.features.geometry import GeometryFeatures
from src.pose.schema import CANONICAL_JOINT_ORDER, PersonPose

_IDX_L_SH = CANONICAL_JOINT_ORDER.index("left_shoulder")
_IDX_R_SH = CANONICAL_JOINT_ORDER.index("right_shoulder")
_IDX_L_HIP = CANONICAL_JOINT_ORDER.index("left_hip")
_IDX_R_HIP = CANONICAL_JOINT_ORDER.index("right_hip")


def normalize_raw_coco17_sequence(
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    *,
    min_keypoint_confidence: float = 0.3,
    target_length: int = 30,
    bboxes_xyxy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert raw COCO-17 (T, 17, 2) + scores (T, 17) into model-ready tensors.

    Produces identical translation- and scale-normalized features for both offline
    dataset training and live video TemporalBuffer inference.

    Returns:
        sequence: float32 array of shape (5, target_length, 17) with channels
                  [x_norm, y_norm, dx_norm, dy_norm, valid_flag].
        joint_mask: float32 array of shape (target_length, 17) in {0.0, 1.0}.
        valid_frame_count: number of input frames with >= 3 visible joints.
    """
    xy = np.asarray(keypoints_xy, dtype=np.float32)
    sc = np.asarray(keypoint_scores, dtype=np.float32)
    if xy.ndim != 3 or xy.shape[1:] != (17, 2):
        raise ValueError(f"Expected keypoints_xy shape (T, 17, 2), got {xy.shape}")
    if sc.shape != xy.shape[:2]:
        raise ValueError(f"Expected keypoint_scores shape {xy.shape[:2]}, got {sc.shape}")

    raw_len = xy.shape[0]
    norm_xy = np.zeros((target_length, 17, 2), dtype=np.float32)
    joint_mask = np.zeros((target_length, 17), dtype=np.float32)

    use_len = min(raw_len, target_length)
    # Keep the most recent `target_length` frames if raw_len > target_length.
    src_offset = max(0, raw_len - target_length)
    # Right-align into target_length so recent frames sit at the tail.
    dst_offset = target_length - use_len

    valid_frame_count = 0
    for i in range(use_len):
        s_idx = src_offset + i
        d_idx = dst_offset + i
        pts = xy[s_idx]
        conf = sc[s_idx]

        finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(conf)
        non_zero = (np.abs(pts[:, 0]) > 1e-4) | (np.abs(pts[:, 1]) > 1e-4)
        valid = finite & non_zero & (conf >= min_keypoint_confidence)
        if int(valid.sum()) < 3:
            continue

        valid_frame_count += 1
        joint_mask[d_idx, valid] = 1.0

        def _mid(idx_a: int, idx_b: int) -> np.ndarray | None:
            if valid[idx_a] and valid[idx_b]:
                return 0.5 * (pts[idx_a] + pts[idx_b])
            if valid[idx_a]:
                return pts[idx_a].copy()
            if valid[idx_b]:
                return pts[idx_b].copy()
            return None

        sh_mid = _mid(_IDX_L_SH, _IDX_R_SH)
        hip_mid = _mid(_IDX_L_HIP, _IDX_R_HIP)

        if hip_mid is not None:
            origin = hip_mid
        elif sh_mid is not None:
            origin = sh_mid
        else:
            origin = pts[valid].mean(axis=0)

        scale = 0.0
        if sh_mid is not None and hip_mid is not None:
            torso = float(np.linalg.norm(sh_mid - hip_mid))
            if torso >= 4.0:
                scale = torso
        if scale < 4.0 and bboxes_xyxy is not None and s_idx < len(bboxes_xyxy):
            bbox_h = float(bboxes_xyxy[s_idx][3] - bboxes_xyxy[s_idx][1])
            if bbox_h >= 8.0:
                scale = bbox_h * 0.45
        if scale < 4.0:
            ys = pts[valid, 1]
            span = float(ys.max() - ys.min())
            scale = max(10.0, span * 0.45)

        centered = (pts[valid] - origin) / scale
        norm_xy[d_idx, valid] = np.clip(centered, -5.0, 5.0)

    # Compute frame-to-frame normalized velocities masked by consecutive validity.
    vel_xy = np.zeros_like(norm_xy)
    if target_length > 1:
        both_valid = joint_mask[1:] * joint_mask[:-1]
        vel_xy[1:] = (norm_xy[1:] - norm_xy[:-1]) * both_valid[:, :, None]
        vel_xy[1:] = np.clip(vel_xy[1:], -3.0, 3.0)

    # Stack into (C=5, T, V=17)
    seq = np.stack(
        [
            norm_xy[:, :, 0],
            norm_xy[:, :, 1],
            vel_xy[:, :, 0],
            vel_xy[:, :, 1],
            joint_mask,
        ],
        axis=0,
    ).astype(np.float32)
    return seq, joint_mask, valid_frame_count


@dataclass(frozen=True)
class TrackStep:
    """Single timestamped skeleton + geometry snapshot stored in a track's temporal buffer."""

    frame_index: int
    timestamp_ms: float
    coords_xy: np.ndarray  # (17, 2)
    scores: np.ndarray  # (17,)
    bbox_xyxy: np.ndarray  # (4,)
    geometry: GeometryFeatures


class TemporalBuffer:
    """Rolling per-track window buffer for temporal action and fall-like analysis."""

    def __init__(self, *, window_size: int = 30, max_history: int = 90) -> None:
        self.window_size = max(5, int(window_size))
        self.max_history = max(self.window_size, int(max_history))
        self._buffers: dict[int, deque[TrackStep]] = {}
        self._last_seen_ms: dict[int, float] = {}

    def clear(self) -> None:
        self._buffers.clear()
        self._last_seen_ms.clear()

    def update(
        self,
        person: PersonPose,
        geometry: GeometryFeatures,
    ) -> int | None:
        if person.track_id is None:
            return None

        tid = int(person.track_id)
        coords = np.zeros((17, 2), dtype=np.float32)
        scores = np.zeros((17,), dtype=np.float32)
        for idx, name in enumerate(CANONICAL_JOINT_ORDER):
            kp = person.keypoints.get(name)
            if kp is not None and math.isfinite(kp.x) and math.isfinite(kp.y):
                coords[idx, 0] = float(kp.x)
                coords[idx, 1] = float(kp.y)
                scores[idx] = float(kp.confidence) if kp.visible else 0.0

        step = TrackStep(
            frame_index=person.frame_index,
            timestamp_ms=person.timestamp_ms,
            coords_xy=coords,
            scores=scores,
            bbox_xyxy=np.asarray(person.bbox_xyxy, dtype=np.float32),
            geometry=geometry,
        )
        buf = self._buffers.get(tid)
        if buf is None:
            buf = deque(maxlen=self.max_history)
            self._buffers[tid] = buf
        buf.append(step)
        self._last_seen_ms[tid] = person.timestamp_ms
        return tid

    def get_steps(self, track_id: int) -> list[TrackStep]:
        buf = self._buffers.get(track_id)
        return list(buf) if buf is not None else []

    def build_sequence(
        self,
        track_id: int,
        *,
        min_keypoint_confidence: float = 0.3,
    ) -> tuple[np.ndarray, np.ndarray, int] | None:
        buf = self._buffers.get(track_id)
        if not buf:
            return None
        recent = list(buf)[-self.window_size :]
        xy = np.stack([s.coords_xy for s in recent], axis=0)
        sc = np.stack([s.scores for s in recent], axis=0)
        bboxes = np.stack([s.bbox_xyxy for s in recent], axis=0)
        return normalize_raw_coco17_sequence(
            xy,
            sc,
            min_keypoint_confidence=min_keypoint_confidence,
            target_length=self.window_size,
            bboxes_xyxy=bboxes,
        )

    def prune_stale(self, current_timestamp_ms: float, *, max_age_ms: float = 5000.0) -> None:
        stale = [
            tid
            for tid, last_ts in self._last_seen_ms.items()
            if (current_timestamp_ms - last_ts) > max_age_ms
        ]
        for tid in stale:
            self._buffers.pop(tid, None)
            self._last_seen_ms.pop(tid, None)
