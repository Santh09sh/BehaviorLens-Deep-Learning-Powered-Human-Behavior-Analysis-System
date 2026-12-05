"""Image reading and atomic writing utilities backed by OpenCV."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.media.validation import DecodedImage, validate_image_bytes, validate_image_file


class ImageReader:
    """Validated local image reader returning BGR arrays and image metadata."""

    def __init__(
        self,
        *,
        max_size_mb: int = 20,
        allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    ) -> None:
        self.max_size_mb = max_size_mb
        self.allowed_extensions = allowed_extensions

    def read_bytes(self, data: bytes, filename: str) -> DecodedImage:
        return validate_image_bytes(
            data,
            filename,
            max_size_mb=self.max_size_mb,
            allowed_extensions=self.allowed_extensions,
        )

    def read_file(self, path: Path) -> DecodedImage:
        return validate_image_file(
            path,
            max_size_mb=self.max_size_mb,
            allowed_extensions=self.allowed_extensions,
        )


def save_image_atomic(image_bgr: np.ndarray, output_path: Path) -> Path:
    """Write an image atomically via a temporary file in the target directory."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower() or ".png"
    tmp_path = dest.with_name(f".tmp_{dest.stem}_{os.getpid()}{suffix}")

    success, encoded = cv2.imencode(suffix, image_bgr)
    if not success:
        raise RuntimeError(f"Failed to encode image as '{suffix}' for {dest}")

    tmp_path.write_bytes(encoded.tobytes())
    tmp_path.replace(dest)
    return dest
