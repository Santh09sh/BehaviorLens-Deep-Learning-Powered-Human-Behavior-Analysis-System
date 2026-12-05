"""Unit and integration tests for M2 streaming video validation, processing, and UI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.application.analysis_service import AnalysisService
from src.application.job_manager import (
    PRESET_FAST,
    JobCancellationToken,
    VideoProcessingProgress,
)
from src.config import AppSettings
from src.media.validation import MediaValidationError, validate_video_file
from src.media.video_io import VideoReader, VideoWriter
from tests.test_pose_image_mvp import _StubPoseEstimator


def _make_synthetic_video(
    output_path: Path,
    frames: list[np.ndarray],
    *,
    fps: float = 15.0,
    prefer_h264: bool = False,
) -> Path:
    assert len(frames) > 0
    h, w = frames[0].shape[:2]
    with VideoWriter(
        output_path, width=w, height=h, fps=fps, prefer_h264=prefer_h264
    ) as writer:
        for frame in frames:
            writer.write(frame)
    return output_path


def _blank_frames(count: int, width: int = 320, height: int = 240) -> list[np.ndarray]:
    return [np.full((height, width, 3), 180 + (i * 5) % 50, dtype=np.uint8) for i in range(count)]


def test_video_validation_rejects_corrupt_empty_bad_ext_and_over_duration(
    tmp_path: Path,
) -> None:
    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    with pytest.raises(MediaValidationError, match="empty"):
        validate_video_file(empty_vid)

    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"not-a-valid-mp4-stream")
    with pytest.raises(MediaValidationError, match="Unable to"):
        validate_video_file(corrupt_vid)

    bad_ext = tmp_path / "clip.mkv"
    bad_ext.write_bytes(b"1234")
    with pytest.raises(MediaValidationError, match="Unsupported file extension"):
        validate_video_file(bad_ext)

    short_vid = _make_synthetic_video(
        tmp_path / "too_long.mp4",
        _blank_frames(15),
        fps=5.0,
    )
    # 15 frames @ 5 fps = 3.0 s -> exceeds 2 s limit
    with pytest.raises(MediaValidationError, match="duration"):
        validate_video_file(short_vid, max_duration_sec=2)


def test_video_reader_handles_invalid_or_missing_fps_safely(
    tmp_path: Path, monkeypatch
) -> None:
    clip = _make_synthetic_video(tmp_path / "short.mp4", _blank_frames(4), fps=10.0)

    orig_cap_cls = cv2.VideoCapture

    class _ZeroFpsCapture:
        def __init__(self, path: str) -> None:
            self._inner = orig_cap_cls(path)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 0.0  # Simulate missing/invalid container FPS
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return 0.0  # Simulate stalled container timestamp
            return self._inner.get(prop_id)

        def read(self):
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", _ZeroFpsCapture)

    with VideoReader(clip, fallback_fps=25.0) as reader:
        meta = reader.metadata()
        assert meta.fps == 25.0
        assert meta.fps_is_estimated is True
        timestamps = [frame.timestamp_ms for frame in reader]

    assert len(timestamps) == 4
    assert all(timestamps[i] < timestamps[i + 1] for i in range(len(timestamps) - 1))


def test_video_pipeline_short_no_person_clip_h264_and_sampling(
    tmp_path: Path,
) -> None:
    src_clip = _make_synthetic_video(
        tmp_path / "no_person.mp4",
        _blank_frames(6, width=321, height=241),  # Odd dims test even-pad in ffmpeg
        fps=12.0,
    )

    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=_StubPoseEstimator(person_count=0))

    progress_events: list[VideoProcessingProgress] = []
    result = service.analyze_video_bytes(
        src_clip.read_bytes(),
        "no_person.mp4",
        preset_name=PRESET_FAST.name,
        frame_sample=2,
        imgsz=480,
        prefer_h264=True,
        progress_callback=progress_events.append,
    )

    assert result.cancelled is False
    assert result.raw_upload_deleted is True
    assert not list(result.job_dir.glob("raw_*"))
    assert result.annotated_video_path.is_file()
    assert result.json_report_path.is_file()
    assert result.telemetry["frames_read"] == 6
    assert result.telemetry["frames_inferred"] == 3
    assert result.telemetry["frames_written"] == 6
    assert result.telemetry["effective_processed_fps"] > 0
    assert result.telemetry["encoder_backend"] == "ffmpeg_libx264"
    assert len(progress_events) == 6

    # Verify annotated MP4 re-opens and decodes cleanly
    out_meta = validate_video_file(result.annotated_video_path)
    assert out_meta.frame_count == 6

    payload = json.loads(result.json_report_path.read_text(encoding="utf-8"))
    assert payload["telemetry"]["frames_inferred"] == 3
    assert len(payload["frames"]) == 6
    assert all(f["person_count"] == 0 for f in payload["frames"])


def test_video_pipeline_cancellation_mid_stream(tmp_path: Path) -> None:
    src_clip = _make_synthetic_video(
        tmp_path / "cancel_test.mp4",
        _blank_frames(8),
        fps=10.0,
    )
    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=_StubPoseEstimator(person_count=1))
    token = JobCancellationToken()

    def _on_prog(prog: VideoProcessingProgress) -> None:
        if prog.frames_read >= 3:
            token.cancel()

    result = service.analyze_video_bytes(
        src_clip.read_bytes(),
        "cancel_test.mp4",
        progress_callback=_on_prog,
        cancel_check=token.is_cancelled,
    )

    assert result.cancelled is True
    assert result.telemetry["frames_read"] == 3
    assert result.raw_upload_deleted is True
    assert result.annotated_video_path.is_file()


def test_real_yolo_pose_video_clip_end_to_end(tmp_path: Path) -> None:
    from ultralytics.utils import ASSETS

    from src.pose.yolo_pose import YoloPoseEstimator

    models_dir = Path("models")
    weight_file = models_dir / "yolo26n-pose.pt"
    if not weight_file.is_file():
        pytest.skip("yolo26n-pose.pt not present locally in models/")

    bus_bgr = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    assert bus_bgr is not None
    resized_bus = cv2.resize(bus_bgr, (480, 640))
    blank = np.full((640, 480, 3), 210, dtype=np.uint8)
    clip_frames = [blank, blank, resized_bus, resized_bus, resized_bus, resized_bus]
    src_clip = _make_synthetic_video(tmp_path / "real_mix.mp4", clip_frames, fps=10.0)

    estimator = YoloPoseEstimator(model_name="yolo26n-pose.pt", models_dir=models_dir)
    estimator.load("auto")

    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=models_dir,
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=estimator)

    result = service.analyze_video_bytes(
        src_clip.read_bytes(),
        "real_mix.mp4",
        preset_name="Balanced",
        frame_sample=1,
        imgsz=640,
        prefer_h264=True,
    )

    assert result.telemetry["frames_read"] == 6
    assert result.telemetry["frames_inferred"] == 6
    assert result.telemetry["encoder_backend"] == "ffmpeg_libx264"
    assert result.preview_comparison_path is not None
    assert result.preview_comparison_path.is_file()

    frames = result.json_payload["frames"]
    assert frames[0]["person_count"] == 0
    # ByteTrack requires a confirmation frame after prior blank frames before emitting track IDs
    assert frames[3]["person_count"] >= 2


def test_streamlit_analyze_video_page_renders() -> None:
    from streamlit.testing.v1 import AppTest

    project_root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=20)
    app.run()
    assert not app.exception

    app.switch_page("pages/2_Analyze_Video.py").run()
    assert not app.exception
