"""Presets, progress telemetry, and cancellation primitives for video analysis jobs."""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class ProcessingPreset:
    """Named video inference preset controlling sampling rate and input size."""

    name: str
    frame_sample: int
    imgsz: int
    description: str


PRESET_FAST = ProcessingPreset(
    name="Fast",
    frame_sample=2,
    imgsz=480,
    description="Samples 1 of every 2 frames at 480px inference size for quicker throughput.",
)

PRESET_BALANCED = ProcessingPreset(
    name="Balanced",
    frame_sample=1,
    imgsz=640,
    description="Processes every frame at 640px inference size; recommended for short clips and fast motion.",
)

PRESETS: dict[str, ProcessingPreset] = {
    "Fast": PRESET_FAST,
    "Balanced": PRESET_BALANCED,
}


@dataclass(frozen=True)
class VideoProcessingProgress:
    """Live progress and stage timing snapshot during streaming video analysis."""

    frames_read: int
    frames_inferred: int
    total_frames_estimated: int
    elapsed_sec: float
    effective_fps: float
    decode_ms_total: float
    inference_ms_total: float
    render_ms_total: float
    progress_ratio: float


class JobCancellationToken:
    """Thread-safe cancellation flag checked between streamed video frames."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()
