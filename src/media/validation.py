"""Media upload validation and safe server-side filename helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


class MediaValidationError(ValueError):
    """Raised when an uploaded media file fails format, size, or decode checks."""


@dataclass(frozen=True)
class DecodedImage:
    """Validated and decoded BGR image with source metadata."""

    image_bgr: np.ndarray
    width: int
    height: int
    channels: int
    size_bytes: int
    extension: str
    safe_filename: str


@dataclass(frozen=True)
class VideoMetadata:
    """Validated video stream metadata."""

    width: int
    height: int
    fps: float
    fps_is_estimated: bool
    frame_count: int
    duration_sec: float | None
    size_bytes: int
    extension: str
    safe_filename: str
    codec_fourcc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "fps_is_estimated": self.fps_is_estimated,
            "frame_count": self.frame_count,
            "duration_sec": (
                round(self.duration_sec, 3) if self.duration_sec is not None else None
            ),
            "size_bytes": self.size_bytes,
            "extension": self.extension,
            "codec_fourcc": self.codec_fourcc,
        }


def generate_safe_filename(
    original_name: str,
    allowed_extensions: tuple[str, ...],
    *,
    prefix: str = "media",
) -> str:
    """Generate a sanitized server-side filename, ignoring caller path components."""
    clean_name = Path(original_name or "").name
    suffix = Path(clean_name).suffix.lower()
    normalized_allowed = {ext.lower() for ext in allowed_extensions}
    if not suffix or suffix not in normalized_allowed:
        allowed_str = ", ".join(sorted(normalized_allowed))
        raise MediaValidationError(
            f"Unsupported file extension '{suffix or '(none)'}'. Allowed: {allowed_str}."
        )
    return f"{prefix}_{uuid4().hex[:12]}{suffix}"


def validate_image_bytes(
    data: bytes,
    filename: str,
    *,
    max_size_mb: int = 20,
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> DecodedImage:
    """Validate extension, file size, and actual OpenCV decode for an image payload."""
    if not data:
        raise MediaValidationError("Uploaded image file is empty (0 bytes).")

    safe_name = generate_safe_filename(filename, allowed_extensions, prefix="img")
    size_bytes = len(data)
    max_bytes = int(max_size_mb) * 1024 * 1024
    if size_bytes > max_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        raise MediaValidationError(
            f"Image size ({actual_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
        )

    buffer = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise MediaValidationError(
            f"Unable to decode '{Path(filename).name}' as a valid image. The file may be corrupted or mislabeled."
        )

    if decoded.ndim == 2:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
    if decoded.ndim != 3 or decoded.shape[2] not in (3, 4):
        raise MediaValidationError(
            f"Unsupported decoded image shape {decoded.shape}; expected 3-channel color image."
        )
    if decoded.shape[2] == 4:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR)

    height, width, channels = decoded.shape
    if width <= 0 or height <= 0:
        raise MediaValidationError("Decoded image has invalid zero dimensions.")

    return DecodedImage(
        image_bgr=decoded,
        width=int(width),
        height=int(height),
        channels=int(channels),
        size_bytes=size_bytes,
        extension=Path(safe_name).suffix.lower(),
        safe_filename=safe_name,
    )


def validate_image_file(
    path: Path,
    *,
    max_size_mb: int = 20,
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> DecodedImage:
    """Validate and decode an image file on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MediaValidationError(f"Image file does not exist: {file_path}")
    data = file_path.read_bytes()
    return validate_image_bytes(
        data,
        file_path.name,
        max_size_mb=max_size_mb,
        allowed_extensions=allowed_extensions,
    )


def _decode_fourcc(fourcc_val: float) -> str:
    try:
        code = int(fourcc_val)
        chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
        cleaned = "".join(ch if ch.isprintable() else "?" for ch in chars)
        return cleaned.strip() or "unknown"
    except Exception:
        return "unknown"


def validate_video_file(
    path: Path,
    *,
    original_filename: str | None = None,
    max_size_mb: int = 250,
    max_duration_sec: int = 180,
    allowed_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov"),
    fallback_fps: float = 30.0,
) -> VideoMetadata:
    """Validate video extension, size, duration, and actual OpenCV frame decode."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MediaValidationError(f"Video file does not exist: {file_path}")

    display_name = original_filename or file_path.name
    safe_name = generate_safe_filename(display_name, allowed_extensions, prefix="vid")
    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        raise MediaValidationError("Uploaded video file is empty (0 bytes).")

    max_bytes = int(max_size_mb) * 1024 * 1024
    if size_bytes > max_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        raise MediaValidationError(
            f"Video size ({actual_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
        )

    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise MediaValidationError(
                f"Unable to open '{Path(display_name).name}' as a video stream."
            )

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_is_estimated = False
        if math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0.0 or raw_fps > 240.0:
            fps = float(fallback_fps)
            fps_is_estimated = True
        else:
            fps = raw_fps

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count < 0:
            frame_count = 0

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise MediaValidationError(
                f"Unable to decode video frames from '{Path(display_name).name}'. The file may be corrupt or use an unsupported codec."
            )

        height, width = first_frame.shape[:2]
        if width <= 0 or height <= 0:
            raise MediaValidationError("Decoded video frame has invalid zero dimensions.")

        duration_sec = (frame_count / fps) if frame_count > 0 else None
        if duration_sec is not None and duration_sec > float(max_duration_sec):
            raise MediaValidationError(
                f"Video duration ({duration_sec:.1f} s) exceeds the {max_duration_sec} s limit."
            )

        codec_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()

    return VideoMetadata(
        width=int(width),
        height=int(height),
        fps=float(fps),
        fps_is_estimated=fps_is_estimated,
        frame_count=frame_count,
        duration_sec=duration_sec,
        size_bytes=size_bytes,
        extension=Path(safe_name).suffix.lower(),
        safe_filename=safe_name,
        codec_fourcc=codec_fourcc,
    )
