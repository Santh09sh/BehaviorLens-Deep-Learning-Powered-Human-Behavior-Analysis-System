"""Abstract PoseEstimator interface and device selection helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from src.pose.schema import PersonPose


def resolve_torch_device(requested_device: str = "auto") -> tuple[str, str | None]:
    """Resolve runtime device with safe CPU fallback when CUDA is unavailable.

    Returns:
        Tuple of (resolved_device, optional_fallback_notice).
    """
    normalized = (requested_device or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())

    if normalized == "cpu":
        return "cpu", None

    if normalized == "auto":
        if cuda_ok:
            return "cuda:0", None
        return "cpu", "CUDA unavailable; falling back to CPU."

    if normalized.startswith("cuda") or normalized.isdigit():
        if cuda_ok:
            if normalized.isdigit():
                idx = int(normalized)
                if idx < torch.cuda.device_count():
                    return f"cuda:{idx}", None
                return "cuda:0", f"Requested GPU {idx} not found; using cuda:0."
            return normalized, None
        return "cpu", f"Requested device '{requested_device}' unavailable; falling back to CPU."

    return "cpu", f"Unrecognized device '{requested_device}'; falling back to CPU."


class PoseEstimator(ABC):
    """Stable interface for modular 2D pose estimation backends."""

    @abstractmethod
    def load(self, device: str = "auto") -> None:
        """Load underlying model weights onto the resolved compute device."""

    @abstractmethod
    def infer_image(
        self,
        image_bgr: np.ndarray,
        *,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        min_keypoint_confidence: float = 0.3,
    ) -> list[PersonPose]:
        """Run pose estimation on a single BGR image array."""

    @abstractmethod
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
        """Run pose estimation on a single BGR video frame with timing context."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return backend name, model version, active device, and license notes."""
