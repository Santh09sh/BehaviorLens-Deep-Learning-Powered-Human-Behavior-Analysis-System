"""Optional secondary MediaPipe Pose Landmarker adapter (33 landmarks -> canonical 17)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.pose.base import PoseEstimator
from src.pose.schema import (
    PersonPose,
    compute_pose_quality,
    mediapipe33_to_canonical_keypoints,
)

DEFAULT_MEDIAPIPE_MODEL_NAME = "pose_landmarker_lite.task"
MEDIAPIPE_POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


class MediaPipePoseEstimator(PoseEstimator):
    """Lightweight optional pose backend using MediaPipe Pose Landmarker (Apache-2.0)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MEDIAPIPE_MODEL_NAME,
        models_dir: Path | None = None,
        *,
        num_poses: int = 2,
        auto_download: bool = True,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir) if models_dir is not None else Path("models")
        self.num_poses = max(1, int(num_poses))
        self.auto_download = auto_download

        self._landmarker: Any = None
        self._model_path: Path = self.models_dir / Path(model_name).name
        self._device: str = "cpu"

    def load(self, device: str = "auto") -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.models_dir.mkdir(parents=True, exist_ok=True)
        if not self._model_path.is_file():
            if not self.auto_download:
                raise FileNotFoundError(
                    f"MediaPipe task bundle not found at {self._model_path}."
                )
            urllib.request.urlretrieve(MEDIAPIPE_POSE_TASK_URL, self._model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=self.num_poses,
            min_pose_detection_confidence=0.25,
            min_pose_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._device = "cpu"
        self._mp = mp

    def supports_tracking(self) -> bool:
        return False  # TrackerAdapter supplies IoUTracker fallback for video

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
        if self._landmarker is None:
            self.load("cpu")

        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result or not result.pose_landmarks:
            return []

        persons: list[PersonPose] = []
        for landmarks in result.pose_landmarks:
            keypoints = mediapipe33_to_canonical_keypoints(
                landmarks,
                image_width=w,
                image_height=h,
                min_keypoint_confidence=min_keypoint_confidence,
            )
            quality = compute_pose_quality(
                keypoints,
                min_keypoint_confidence=min_keypoint_confidence,
            )
            visible_pts = [
                (kp.x, kp.y)
                for kp in keypoints.values()
                if kp.visible
            ]
            if not visible_pts:
                xs = [max(0.0, min(float(w), float(lm.x) * w)) for lm in landmarks]
                ys = [max(0.0, min(float(h), float(lm.y) * h)) for lm in landmarks]
            else:
                xs = [pt[0] for pt in visible_pts]
                ys = [pt[1] for pt in visible_pts]
            pad_x = max(8.0, 0.05 * w)
            pad_y = max(8.0, 0.05 * h)
            bbox = [
                max(0.0, min(xs) - pad_x),
                max(0.0, min(ys) - pad_y),
                min(float(w), max(xs) + pad_x),
                min(float(h), max(ys) + pad_y),
            ]
            if quality.mean_confidence < conf_threshold and not quality.is_usable:
                continue

            persons.append(
                PersonPose(
                    track_id=None,
                    bbox_xyxy=bbox,
                    detection_confidence=float(quality.mean_confidence),
                    keypoints=keypoints,
                    backend_name="mediapipe_pose_landmarker",
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    pose_quality=quality,
                    native_layout="mediapipe33->coco17",
                )
            )
        return persons

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_name": "mediapipe_pose_landmarker",
            "model_name": Path(self.model_name).name,
            "model_path": str(self._model_path),
            "loaded": self._landmarker is not None,
            "device": self._device,
            "keypoint_layout": "mediapipe33->coco17",
            "supports_tracking": False,
            "license_notice": "MediaPipe is Apache-2.0 licensed.",
        }
