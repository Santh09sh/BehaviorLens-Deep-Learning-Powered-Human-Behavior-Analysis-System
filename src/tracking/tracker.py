"""Within-video temporary tracking adapters (ByteTrack primary + IoU fallback)."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from src.pose.base import PoseEstimator
from src.pose.schema import PersonPose


def _bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 0.0 else 0.0


class IoUTracker:
    """Lightweight fallback tracker for PoseEstimator backends without native tracking."""

    def __init__(self, *, iou_threshold: float = 0.3, max_missed_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self._tracks: dict[int, tuple[list[float], int]] = {}  # id -> (bbox, missed_count)

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, persons: Sequence[PersonPose]) -> list[PersonPose]:
        if not persons:
            expired = []
            for tid, (bbox, missed) in self._tracks.items():
                if missed + 1 > self.max_missed_frames:
                    expired.append(tid)
                else:
                    self._tracks[tid] = (bbox, missed + 1)
            for tid in expired:
                self._tracks.pop(tid, None)
            return []

        track_ids = list(self._tracks.keys())
        used_tracks: set[int] = set()
        assigned_ids: list[int] = [-1] * len(persons)

        # Greedy highest-IoU assignment
        candidates: list[tuple[float, int, int]] = []
        for p_idx, person in enumerate(persons):
            for tid in track_ids:
                iou = _bbox_iou(person.bbox_xyxy, self._tracks[tid][0])
                if iou >= self.iou_threshold:
                    candidates.append((iou, p_idx, tid))
        candidates.sort(reverse=True, key=lambda item: item[0])

        for _, p_idx, tid in candidates:
            if assigned_ids[p_idx] != -1 or tid in used_tracks:
                continue
            assigned_ids[p_idx] = tid
            used_tracks.add(tid)
            self._tracks[tid] = (list(persons[p_idx].bbox_xyxy), 0)

        for p_idx, person in enumerate(persons):
            if assigned_ids[p_idx] == -1:
                tid = self._next_id
                self._next_id += 1
                assigned_ids[p_idx] = tid
                used_tracks.add(tid)
                self._tracks[tid] = (list(person.bbox_xyxy), 0)

        # Age unmatched tracks
        for tid in list(self._tracks.keys()):
            if tid not in used_tracks:
                bbox, missed = self._tracks[tid]
                if missed + 1 > self.max_missed_frames:
                    self._tracks.pop(tid, None)
                else:
                    self._tracks[tid] = (bbox, missed + 1)

        return [
            replace(person, track_id=assigned_ids[idx])
            for idx, person in enumerate(persons)
        ]


class TrackerAdapter:
    """Assigns temporary within-video track IDs using ByteTrack or IoU fallback."""

    def __init__(
        self,
        estimator: PoseEstimator,
        *,
        tracker_config: str = "bytetrack.yaml",
        use_native_tracker: bool = True,
    ) -> None:
        self.estimator = estimator
        self.tracker_config = tracker_config
        self.use_native_tracker = use_native_tracker
        self._iou_fallback = IoUTracker()

    @property
    def backend_mode(self) -> str:
        supports = bool(
            self.use_native_tracker
            and hasattr(self.estimator, "track_frame")
            and getattr(self.estimator, "supports_tracking", lambda: False)()
        )
        return f"native:{self.tracker_config}" if supports else "fallback:iou_tracker"

    def reset(self) -> None:
        self._iou_fallback.reset()
        if hasattr(self.estimator, "reset_tracker"):
            self.estimator.reset_tracker()

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        if self.backend_mode.startswith("native:"):
            return self.estimator.track_frame(  # type: ignore[attr-defined]
                frame_bgr,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                conf_threshold=conf_threshold,
                imgsz=imgsz,
                min_keypoint_confidence=min_keypoint_confidence,
                tracker_config=self.tracker_config,
            )

        detections = self.estimator.infer_frame(
            frame_bgr,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            min_keypoint_confidence=min_keypoint_confidence,
        )
        return self._iou_fallback.update(detections)
