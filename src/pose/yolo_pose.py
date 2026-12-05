"""Ultralytics YOLO nano pose estimation adapter implementing PoseEstimator."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from src.pose.base import PoseEstimator, resolve_torch_device
from src.pose.schema import (
    PersonPose,
    coco17_to_canonical_keypoints,
    compute_pose_quality,
)

DEFAULT_YOLO_POSE_MODEL = "yolo26n-pose.pt"


class YoloPoseEstimator(PoseEstimator):
    """Multi-person 2D pose estimator backed by an Ultralytics YOLO pose checkpoint."""

    def __init__(
        self,
        model_name: str = DEFAULT_YOLO_POSE_MODEL,
        models_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir) if models_dir is not None else None
        self._model: Any = None
        self._device: str = "cpu"
        self._fallback_notice: str | None = None
        self._resolved_model_path: str = model_name

    def _resolve_weights_argument(self) -> str:
        candidate = Path(self.model_name)
        if candidate.is_file():
            return str(candidate)
        if self.models_dir is not None:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            local_weight = self.models_dir / candidate.name
            return str(local_weight)
        return self.model_name

    def load(self, device: str = "auto") -> None:
        from ultralytics import YOLO

        resolved_device, notice = resolve_torch_device(device)
        weights_arg = self._resolve_weights_argument()
        self._model = YOLO(weights_arg)

        # If Ultralytics downloaded into CWD while models_dir was specified, relocate cleanly.
        if self.models_dir is not None:
            target = self.models_dir / Path(self.model_name).name
            cwd_weight = Path.cwd() / Path(self.model_name).name
            if not target.is_file() and cwd_weight.is_file():
                shutil.move(str(cwd_weight), str(target))
                self._model = YOLO(str(target))
            self._resolved_model_path = str(target if target.is_file() else weights_arg)
        else:
            self._resolved_model_path = weights_arg

        self._device = resolved_device
        self._fallback_notice = notice

    def supports_tracking(self) -> bool:
        return True

    def reset_tracker(self) -> None:
        """Reset Ultralytics persistent tracker state so IDs stay scoped to one video."""
        if self._model is None:
            return
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None:
            trackers = getattr(predictor, "trackers", None)
            if trackers:
                for trk in trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
                delattr(predictor, "trackers")

    def _parse_results(
        self,
        results: Any,
        *,
        frame_index: int,
        timestamp_ms: float,
        min_keypoint_confidence: float,
    ) -> list[PersonPose]:
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return []

        boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
        boxes_conf = result.boxes.conf.detach().cpu().numpy()
        boxes_ids = (
            result.boxes.id.detach().cpu().numpy()
            if getattr(result.boxes, "id", None) is not None
            else None
        )
        kpts_data = result.keypoints.data.detach().cpu().numpy()

        persons: list[PersonPose] = []
        for idx in range(len(boxes_xyxy)):
            raw_kpts = kpts_data[idx] if idx < len(kpts_data) else []
            if len(raw_kpts) == 0:
                continue
            keypoints = coco17_to_canonical_keypoints(
                raw_kpts,
                min_keypoint_confidence=min_keypoint_confidence,
            )
            quality = compute_pose_quality(
                keypoints,
                min_keypoint_confidence=min_keypoint_confidence,
            )
            track_id = int(boxes_ids[idx]) if boxes_ids is not None else None
            persons.append(
                PersonPose(
                    track_id=track_id,
                    bbox_xyxy=[float(v) for v in boxes_xyxy[idx].tolist()],
                    detection_confidence=float(boxes_conf[idx]),
                    keypoints=keypoints,
                    backend_name="ultralytics_yolo_pose",
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    pose_quality=quality,
                    native_layout="coco17",
                )
            )
        return persons

    def infer_image(
        self,
        image_bgr: np.ndarray,
        *,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        return self.infer_frame(
            image_bgr,
            frame_index=0,
            timestamp_ms=0.0,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            min_keypoint_confidence=min_keypoint_confidence,
        )

    def infer_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        if self._model is None:
            self.load("auto")

        results = self._model.predict(
            source=frame_bgr,
            imgsz=imgsz,
            conf=conf_threshold,
            device=self._device,
            verbose=False,
        )
        return self._parse_results(
            results,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            min_keypoint_confidence=min_keypoint_confidence,
        )

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_ms: float = 0.0,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
        tracker_config: str = "bytetrack.yaml",
    ) -> list[PersonPose]:
        """Run pose estimation + persistent within-video tracking (ByteTrack default)."""
        if self._model is None:
            self.load("auto")

        results = self._model.track(
            source=frame_bgr,
            persist=True,
            tracker=tracker_config,
            imgsz=imgsz,
            conf=conf_threshold,
            device=self._device,
            verbose=False,
        )
        return self._parse_results(
            results,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            min_keypoint_confidence=min_keypoint_confidence,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_name": "ultralytics_yolo_pose",
            "model_name": Path(self.model_name).name,
            "model_path": self._resolved_model_path,
            "loaded": self._model is not None,
            "device": self._device,
            "fallback_notice": self._fallback_notice,
            "keypoint_layout": "coco17",
            "supports_tracking": True,
            "license_notice": "Ultralytics uses AGPL-3.0 or Enterprise licensing.",
        }
