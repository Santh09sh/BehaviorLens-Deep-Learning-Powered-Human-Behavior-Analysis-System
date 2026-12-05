"""Unit tests for media validation, safe filenames, and image decoding."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.media.validation import (
    MediaValidationError,
    generate_safe_filename,
    validate_image_bytes,
)


def _encode_png(width: int = 120, height: int = 80) -> bytes:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_generate_safe_filename_strips_traversal_and_rejects_bad_ext() -> None:
    safe = generate_safe_filename("../../secret/photo.JPG", (".jpg", ".png"), prefix="img")
    assert safe.startswith("img_")
    assert safe.endswith(".jpg")
    assert "/" not in safe and "\\" not in safe and ".." not in safe

    with pytest.raises(MediaValidationError, match="Unsupported file extension"):
        generate_safe_filename("malware.exe", (".jpg", ".png"))


def test_validate_image_bytes_accepts_valid_png() -> None:
    payload = _encode_png(160, 90)
    decoded = validate_image_bytes(payload, "sample.png", max_size_mb=5)
    assert decoded.width == 160
    assert decoded.height == 90
    assert decoded.channels == 3
    assert decoded.extension == ".png"


def test_validate_image_bytes_rejects_empty_oversize_and_corrupt() -> None:
    with pytest.raises(MediaValidationError, match="empty"):
        validate_image_bytes(b"", "empty.png")

    with pytest.raises(MediaValidationError, match="exceeds"):
        validate_image_bytes(b"x" * (2 * 1024 * 1024), "big.jpg", max_size_mb=1)

    with pytest.raises(MediaValidationError, match="Unable to decode"):
        validate_image_bytes(b"not-actually-a-jpg", "fake.jpg")
