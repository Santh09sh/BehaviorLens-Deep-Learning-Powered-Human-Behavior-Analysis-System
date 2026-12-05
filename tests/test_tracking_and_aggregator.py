"""Unit and integration tests for within-video tracking and EventAggregator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.analysis.event_aggregator import EventAggregator
from src.application.analysis_service import AnalysisService
from src.config import AppSettings
from src.pose.schema import PersonPose, coco17_to_canonical_keypoints, compute_pose_quality
from src.tracking.tracker import IoUTracker, TrackerAdapter
from tests.test_pose_image_mvp import _StubPoseEstimator, _make_coco_person
from tests.test_video_pipeline import _make_synthetic_video


def _make_person_with_box(x1: float, y1: float, x2: float, y2: float) -> PersonPose:
    raw = _make_coco_person(offset_x=x1 - 150.0)
    kps = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=0.3)
    q = compute_pose_quality(kps, min_keypoint_confidence=0.3)
    return PersonPose(
        track_id=None,
        bbox_xyxy=[x1, y1, x2, y2],
        detection_confidence=0.9,
        keypoints=kps,
        backend_name="stub",
        frame_index=0,
        timestamp_ms=0.0,
        pose_quality=q,
    )


def test_iou_tracker_preserves_ids_and_resets_between_clips() -> None:
    tracker = IoUTracker(iou_threshold=0.3)
    f0 = tracker.update(
        [_make_person_with_box(100, 50, 200, 300), _make_person_with_box(350, 50, 450, 300)]
    )
    assert [p.track_id for p in f0] == [1, 2]

    # Slightly shifted positions on next frame -> IDs stay 1 and 2
    f1 = tracker.update(
        [_make_person_with_box(358, 52, 458, 302), _make_person_with_box(106, 52, 206, 302)]
    )
    assert [p.track_id for p in f1] == [2, 1]

    tracker.reset()
    f_new = tracker.update([_make_person_with_box(350, 50, 450, 300)])
    assert [p.track_id for p in f_new] == [1]


def test_tracker_adapter_fallback_with_stub_estimator() -> None:
    stub = _StubPoseEstimator(person_count=2)
    adapter = TrackerAdapter(stub)
    assert adapter.backend_mode == "fallback:iou_tracker"
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    p1 = adapter.track_frame(frame, frame_index=0, timestamp_ms=0.0)
    p2 = adapter.track_frame(frame, frame_index=1, timestamp_ms=100.0)
    assert [p.track_id for p in p1] == [1, 2]
    assert [p.track_id for p in p2] == [1, 2]


def test_event_aggregator_merges_contiguous_and_splits_on_change_or_gap() -> None:
    agg = EventAggregator(max_gap_ms=300.0)
    agg.add_observation(track_id=1, label="standing", timestamp_ms=0.0, confidence=0.8)
    agg.add_observation(track_id=1, label="standing", timestamp_ms=100.0, confidence=0.9)
    agg.add_observation(track_id=1, label="bending", timestamp_ms=200.0, confidence=0.75)
    # Gap > 300ms creates a separate bending segment
    agg.add_observation(track_id=1, label="bending", timestamp_ms=700.0, confidence=0.8)
    agg.add_observation(track_id=2, label="sitting", timestamp_ms=100.0, confidence=0.85)

    events = agg.finalize()
    assert len(events) == 4
    assert events[0].track_id == 1 and events[0].label == "standing"
    assert events[0].start_ms == 0.0 and events[0].end_ms == 100.0
    assert events[0].evidence["observation_count"] == 2
    assert events[1].track_id == 2 and events[1].label == "sitting"
    assert events[2].track_id == 1 and events[2].label == "bending"
    assert events[3].track_id == 1 and events[3].start_ms == 700.0


def test_real_yolo_bytetrack_tracking_and_posture_events(tmp_path: Path) -> None:
    from ultralytics.utils import ASSETS

    from src.pose.yolo_pose import YoloPoseEstimator

    models_dir = Path("models")
    weight_file = models_dir / "yolo26n-pose.pt"
    if not weight_file.is_file():
        pytest.skip("yolo26n-pose.pt not present locally in models/")

    bus_bgr = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    assert bus_bgr is not None
    resized_bus = cv2.resize(bus_bgr, (480, 640))
    src_clip = _make_synthetic_video(
        tmp_path / "bus_track.mp4",
        [resized_bus] * 5,
        fps=10.0,
    )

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

    res1 = service.analyze_video_bytes(
        src_clip.read_bytes(),
        "bus_track_1.mp4",
        frame_sample=1,
        enable_tracking=True,
        prefer_h264=False,
    )
    assert res1.telemetry["tracker_backend"] == "native:bytetrack.yaml"
    assert len(res1.telemetry["unique_track_ids"]) >= 2
    assert len(res1.json_payload["events"]) >= 1
    assert all(p["track_id"] is not None for p in res1.json_payload["frames"][0]["persons"])

    # Second clip must reset tracker IDs rather than continuing old clip's counter
    res2 = service.analyze_video_bytes(
        src_clip.read_bytes(),
        "bus_track_2.mp4",
        frame_sample=1,
        enable_tracking=True,
        prefer_h264=False,
    )
    assert min(res2.telemetry["unique_track_ids"]) == 1
