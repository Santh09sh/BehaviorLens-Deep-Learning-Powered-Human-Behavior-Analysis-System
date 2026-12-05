"""Unit and integration tests for M5 conservative temporal fall-like event detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.fall_like_detector import (
    FALL_DETECTION_DISCLAIMER,
    FALL_LIKE_EVENT_LABEL,
    FallLikeConfig,
    FallLikeDetector,
)
from src.analysis.posture_rules import assess_person_posture
from src.application.analysis_service import AnalysisService
from src.config import AppSettings
from src.pose.base import PoseEstimator
from src.pose.schema import (
    COCO_KEYPOINT_NAMES,
    PersonPose,
    coco17_to_canonical_keypoints,
    compute_pose_quality,
)
from tests.test_video_pipeline import _blank_frames, _make_synthetic_video


def _build_pose(
    *,
    frame_index: int,
    timestamp_ms: float,
    track_id: int = 1,
    shoulder_xy: tuple[float, float],
    hip_xy: tuple[float, float],
    knee_xy: tuple[float, float],
    ankle_xy: tuple[float, float],
    bbox: list[float],
    kp_conf: float = 0.9,
) -> PersonPose:
    sx, sy = shoulder_xy
    hx, hy = hip_xy
    kx, ky = knee_xy
    ax, ay = ankle_xy
    joints = {
        "nose": (sx, sy - 30.0, kp_conf),
        "left_eye": (sx - 4.0, sy - 34.0, kp_conf),
        "right_eye": (sx + 4.0, sy - 34.0, kp_conf),
        "left_ear": (sx - 8.0, sy - 30.0, kp_conf),
        "right_ear": (sx + 8.0, sy - 30.0, kp_conf),
        "left_shoulder": (sx - 12.0, sy, kp_conf),
        "right_shoulder": (sx + 12.0, sy, kp_conf),
        "left_elbow": (sx - 18.0, sy + 20.0, kp_conf),
        "right_elbow": (sx + 18.0, sy + 20.0, kp_conf),
        "left_wrist": (sx - 20.0, sy + 38.0, kp_conf),
        "right_wrist": (sx + 20.0, sy + 38.0, kp_conf),
        "left_hip": (hx - 10.0, hy, kp_conf),
        "right_hip": (hx + 10.0, hy, kp_conf),
        "left_knee": (kx - 10.0, ky, kp_conf),
        "right_knee": (kx + 10.0, ky, kp_conf),
        "left_ankle": (ax - 10.0, ay, kp_conf),
        "right_ankle": (ax + 10.0, ay, kp_conf),
    }
    raw = [list(joints[name]) for name in COCO_KEYPOINT_NAMES]
    kps = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=0.3)
    quality = compute_pose_quality(kps, min_keypoint_confidence=0.3)
    return PersonPose(
        track_id=track_id,
        bbox_xyxy=bbox,
        detection_confidence=0.92,
        keypoints=kps,
        backend_name="synthetic",
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        pose_quality=quality,
    )


def _upright_pose(idx: int, ts_ms: float, *, kp_conf: float = 0.9) -> PersonPose:
    return _build_pose(
        frame_index=idx,
        timestamp_ms=ts_ms,
        shoulder_xy=(200.0, 100.0),
        hip_xy=(200.0, 200.0),
        knee_xy=(200.0, 280.0),
        ankle_xy=(200.0, 360.0),
        bbox=[170.0, 60.0, 230.0, 370.0],
        kp_conf=kp_conf,
    )


def _horizontal_low_pose(
    idx: int, ts_ms: float, *, dx: float = 0.0, kp_conf: float = 0.9
) -> PersonPose:
    # Torso roughly horizontal at y=330, hip dropped from 200 -> 335, wide bbox
    return _build_pose(
        frame_index=idx,
        timestamp_ms=ts_ms,
        shoulder_xy=(130.0 + dx, 320.0),
        hip_xy=(225.0 + dx, 335.0),
        knee_xy=(295.0 + dx, 340.0),
        ankle_xy=(360.0 + dx, 345.0),
        bbox=[100.0 + dx, 285.0, 380.0 + dx, 375.0],
        kp_conf=kp_conf,
    )


def test_fall_like_detector_triggers_on_synthetic_fall_with_persistence() -> None:
    detector = FallLikeDetector(
        FallLikeConfig(min_persistence_frames=3, min_persistence_ms=300.0, cooldown_ms=5000.0)
    )
    sequence = (
        [_upright_pose(i, i * 100.0) for i in range(4)]  # 0..300ms upright
        + [_horizontal_low_pose(i, i * 100.0) for i in range(4, 12)]  # 400..1100ms low & still
    )
    emitted = []
    for p in sequence:
        geom, _ = assess_person_posture(p, frame_height=480)
        ev = detector.update(p, geom)
        if ev is not None:
            emitted.append(ev)

    assert len(emitted) == 1  # Cooldown prevents duplicate alerts during 700..1100ms
    ev = emitted[0]
    assert ev.label == FALL_LIKE_EVENT_LABEL
    assert ev.severity == "review"
    assert ev.is_heuristic is True
    assert ev.evidence["disclaimer"] == FALL_DETECTION_DISCLAIMER
    assert ev.evidence["hip_drop_norm"] >= 0.45
    assert ev.evidence["torso_angle_deg"] >= 52.0


def test_fall_like_detector_rejects_sitting_bending_spike_and_low_quality() -> None:
    detector = FallLikeDetector()

    # 1) Normal upright sitting (hip drops, torso remains vertical)
    sitting_seq = [_upright_pose(i, i * 100.0) for i in range(4)] + [
        _build_pose(
            frame_index=i,
            timestamp_ms=i * 100.0,
            shoulder_xy=(200.0, 180.0),
            hip_xy=(200.0, 270.0),
            knee_xy=(260.0, 270.0),
            ankle_xy=(260.0, 355.0),
            bbox=[170.0, 140.0, 280.0, 365.0],
        )
        for i in range(4, 12)
    ]
    for p in sitting_seq:
        geom, _ = assess_person_posture(p)
        assert detector.update(p, geom) is None

    # 2) Brief standing bend without hip drop
    detector.reset()
    bending_seq = [_upright_pose(i, i * 100.0) for i in range(4)] + [
        _build_pose(
            frame_index=i,
            timestamp_ms=i * 100.0,
            shoulder_xy=(265.0, 130.0),
            hip_xy=(200.0, 200.0),
            knee_xy=(200.0, 280.0),
            ankle_xy=(200.0, 360.0),
            bbox=[175.0, 95.0, 290.0, 370.0],
        )
        for i in range(4, 10)
    ]
    for p in bending_seq:
        geom, _ = assess_person_posture(p)
        assert detector.update(p, geom) is None

    # 3) Single-frame spike followed by immediate upright recovery (debounce check)
    detector.reset()
    spike_seq = (
        [_upright_pose(i, i * 100.0) for i in range(4)]
        + [_horizontal_low_pose(4, 400.0)]
        + [_upright_pose(i, i * 100.0) for i in range(5, 10)]
    )
    for p in spike_seq:
        geom, _ = assess_person_posture(p)
        assert detector.update(p, geom) is None

    # 4) Low-confidence / occluded horizontal frames (quality gate)
    detector.reset()
    low_q_seq = [_upright_pose(i, i * 100.0) for i in range(4)] + [
        _horizontal_low_pose(i, i * 100.0, kp_conf=0.05) for i in range(4, 10)
    ]
    for p in low_q_seq:
        geom, _ = assess_person_posture(p)
        assert detector.update(p, geom) is None


class _TrajectoryStubEstimator(PoseEstimator):
    """Replays a scripted sequence of PersonPose frames for video service testing."""

    def __init__(self, trajectory: list[PersonPose]) -> None:
        self.trajectory = trajectory

    def load(self, device: str = "auto") -> None:
        return None

    def infer_image(self, image_bgr: np.ndarray, **kwargs) -> list[PersonPose]:
        return []

    def infer_frame(
        self, frame_bgr: np.ndarray, *, frame_index: int = 0, timestamp_ms: float = 0.0, **kwargs
    ) -> list[PersonPose]:
        if frame_index < len(self.trajectory):
            p = self.trajectory[frame_index]
            return [
                PersonPose(
                    track_id=p.track_id,
                    bbox_xyxy=p.bbox_xyxy,
                    detection_confidence=p.detection_confidence,
                    keypoints=p.keypoints,
                    backend_name=p.backend_name,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    pose_quality=p.pose_quality,
                )
            ]
        return []

    def metadata(self) -> dict[str, Any]:
        return {"backend_name": "trajectory_stub", "model_name": "stub-fall-traj", "device": "cpu"}


def test_video_service_emits_fall_like_review_event_end_to_end(tmp_path: Path) -> None:
    mid_fall_1 = _build_pose(
        frame_index=4,
        timestamp_ms=400.0,
        shoulder_xy=(165.0, 180.0),
        hip_xy=(210.0, 255.0),
        knee_xy=(235.0, 310.0),
        ankle_xy=(255.0, 360.0),
        bbox=[140.0, 140.0, 290.0, 370.0],
    )
    mid_fall_2 = _build_pose(
        frame_index=5,
        timestamp_ms=500.0,
        shoulder_xy=(145.0, 260.0),
        hip_xy=(220.0, 300.0),
        knee_xy=(275.0, 325.0),
        ankle_xy=(320.0, 350.0),
        bbox=[120.0, 220.0, 345.0, 370.0],
    )
    traj = (
        [_upright_pose(i, i * 100.0) for i in range(4)]
        + [mid_fall_1, mid_fall_2]
        + [_horizontal_low_pose(i, i * 100.0) for i in range(6, 13)]
    )
    clip = _make_synthetic_video(tmp_path / "fall_clip.mp4", _blank_frames(13, 480, 400), fps=10.0)
    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=tmp_path / "models",
        data_dir=tmp_path / "data",
        delete_raw_uploads_after_processing=True,
    )
    service = AnalysisService(settings=settings, estimator=_TrajectoryStubEstimator(traj))
    res = service.analyze_video_bytes(
        clip.read_bytes(),
        "fall_clip.mp4",
        frame_sample=1,
        enable_tracking=True,
        enable_action_recognition=False,
        enable_fall_detection=True,
        prefer_h264=False,
    )

    assert res.telemetry["fall_like_review_count"] == 1
    review_events = [e for e in res.json_payload["events"] if e["severity"] == "review"]
    assert len(review_events) == 1
    assert review_events[0]["label"] == FALL_LIKE_EVENT_LABEL
    assert "not a medical" in review_events[0]["evidence"]["disclaimer"].lower()
