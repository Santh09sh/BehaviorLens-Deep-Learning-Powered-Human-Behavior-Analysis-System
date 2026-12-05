"""Incremental streaming video reader and browser-compatible video writer."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.media.validation import VideoMetadata, validate_video_file


@dataclass(frozen=True)
class VideoFrame:
    """Single decoded video frame with zero-based index and timestamp in ms."""

    frame_index: int
    timestamp_ms: float
    image_bgr: np.ndarray


class VideoReader:
    """Streaming OpenCV VideoCapture wrapper that never loads a full video into RAM."""

    def __init__(
        self,
        path: Path,
        *,
        original_filename: str | None = None,
        max_size_mb: int = 250,
        max_duration_sec: int = 180,
        allowed_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov"),
        fallback_fps: float = 30.0,
    ) -> None:
        self.path = Path(path)
        self.original_filename = original_filename
        self.max_size_mb = max_size_mb
        self.max_duration_sec = max_duration_sec
        self.allowed_extensions = allowed_extensions
        self.fallback_fps = fallback_fps

        self._cap: cv2.VideoCapture | None = None
        self._meta: VideoMetadata | None = None
        self._frame_index = 0
        self._last_timestamp_ms = -1.0

    def open(self) -> VideoMetadata:
        meta = validate_video_file(
            self.path,
            original_filename=self.original_filename,
            max_size_mb=self.max_size_mb,
            max_duration_sec=self.max_duration_sec,
            allowed_extensions=self.allowed_extensions,
            fallback_fps=self.fallback_fps,
        )
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to reopen validated video: {self.path}")
        self._cap = cap
        self._meta = meta
        self._frame_index = 0
        self._last_timestamp_ms = -1.0
        return meta

    def metadata(self) -> VideoMetadata:
        if self._meta is None:
            return self.open()
        return self._meta

    def read_next(self) -> VideoFrame | None:
        if self._cap is None or self._meta is None:
            self.open()
        assert self._cap is not None and self._meta is not None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        idx = self._frame_index
        pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        fallback_ms = (idx / self._meta.fps) * 1000.0
        # Handle missing/stalled container timestamps safely, especially for variable-FPS clips.
        if pos_ms > self._last_timestamp_ms and (idx == 0 or pos_ms > 0.0):
            ts_ms = pos_ms
        else:
            ts_ms = fallback_ms
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = max(fallback_ms, self._last_timestamp_ms + (1000.0 / self._meta.fps))

        self._last_timestamp_ms = ts_ms
        self._frame_index += 1
        return VideoFrame(frame_index=idx, timestamp_ms=ts_ms, image_bgr=frame)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        while True:
            frame = self.read_next()
            if frame is None:
                break
            yield frame


class VideoWriter:
    """Streaming MP4 video writer preferring browser-playable H.264 via imageio-ffmpeg."""

    def __init__(
        self,
        output_path: Path,
        *,
        width: int,
        height: int,
        fps: float,
        prefer_h264: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1.0, float(fps))
        self.prefer_h264 = prefer_h264

        self._tmp_path = self.output_path.with_name(
            f".tmp_{self.output_path.stem}_{os.getpid()}{self.output_path.suffix or '.mp4'}"
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.encoder_backend: str = "uninitialized"
        self.frames_written: int = 0
        self._closed = False

    def open(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self._tmp_path.exists():
            self._tmp_path.unlink(missing_ok=True)

        if self.prefer_h264:
            ffmpeg_exe = self._find_ffmpeg_exe()
            if ffmpeg_exe is not None:
                cmd = [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{self.width}x{self.height}",
                    "-r",
                    f"{self.fps:.3f}",
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-movflags",
                    "+faststart",
                    str(self._tmp_path),
                ]
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.encoder_backend = "ffmpeg_libx264"
                return

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self._tmp_path),
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"Failed to open OpenCV VideoWriter for '{self._tmp_path}'."
            )
        self._cv_writer = writer
        self.encoder_backend = "opencv_mp4v"

    @staticmethod
    def _find_ffmpeg_exe() -> str | None:
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is None and self._cv_writer is None:
            self.open()

        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))

        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

        self.frames_written += 1

    def close(self, *, commit: bool = True) -> Path | None:
        if self._closed:
            return self.output_path if commit and self.output_path.exists() else None
        self._closed = True

        try:
            if self._proc is not None:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                stderr_bytes = self._proc.stderr.read() if self._proc.stderr else b""
                ret = self._proc.wait(timeout=60)
                if commit and ret != 0:
                    err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"ffmpeg video encoding failed (exit {ret}): {err_msg[-400:]}"
                    )
            if self._cv_writer is not None:
                self._cv_writer.release()

            if commit and self.frames_written > 0 and self._tmp_path.is_file():
                self._tmp_path.replace(self.output_path)
                return self.output_path
        finally:
            if self._tmp_path.exists():
                self._tmp_path.unlink(missing_ok=True)
        return None

    def __enter__(self) -> "VideoWriter":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(commit=(exc_type is None and self.frames_written > 0))
