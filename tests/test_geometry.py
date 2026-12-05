"""Unit tests for joint angles, torso tilt, keypoint normalization, and quality masks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.features.geometry import (
    GeometryExtractor,
    compute_joint_angle_deg,
    compute_torso_angle_from_vertical_deg,
)
from src.pose.schema import (
    COCO_KEYPOINT_NAMES,
    PersonPose,
    coco17_to_canonical_keypoints,
    compute_pose_quality,
    normalize_person_keypoints,
)


def _person_from_dict(
    overrides: dict[str, tuple[float, float, float]],
    *,
    bbox: list[float] | None = None,
    min_kp_conf: float = 0.3,
) -> PersonPose:
    raw = []
    for name in COCO_KEYPOINT_NAMES:
        if name in overrides:
            raw.append(list(overrides[name]))
        else:
            raw.append([0.0, 0.0, 0.0])
    kps = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=min_kp_conf)
    quality = compute_pose_quality(kps, min_keypoint_confidence=min_kp_conf)
    return PersonPose(
        track_id=1,
        bbox_xyxy=bbox or [100.0, 50.0, 220.0, 350.0],
        detection_confidence=0.95,
        keypoints=kps,
        backend_name="synthetic",
        frame_index=0,
        timestamp_ms=0.0,
        pose_quality=quality,
    )


def test_compute_joint_angle_deg_exact_and_degenerate() -> None:
    assert compute_joint_angle_deg((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)) == pytest.approx(90.0, abs=0.05)
    assert compute_joint_angle_deg((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)) == pytest.approx(180.0, abs=0.05)
    assert compute_joint_angle_deg((1.0, 0.0), (0.0, 0.0), (2.0, 0.0)) == pytest.approx(0.0, abs=0.05)
    # Zero-length vector or non-finite inputs safely return None
    assert compute_joint_angle_deg((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)) is None
    assert compute_joint_angle_deg((math.nan, 0.0), (0.0, 0.0), (1.0, 0.0)) is None


def test_compute_torso_angle_from_vertical_deg() -> None:
    # Image +y points down, so shoulder directly above hip is 0 deg.
    assert compute_torso_angle_from_vertical_deg((100.0, 100.0), (100.0, 200.0)) == pytest.approx(0.0, abs=0.05)
    # Leaning 45 deg right
    assert compute_torso_angle_from_vertical_deg((200.0, 100.0), (100.0, 200.0)) == pytest.approx(45.0, abs=0.05)
    # Horizontal torso
    assert compute_torso_angle_from_vertical_deg((200.0, 200.0), (100.0, 200.0)) == pytest.approx(90.0, abs=0.05)


def test_normalize_person_keypoints_is_translation_and_scale_invariant() -> None:
    base = {
        "left_shoulder": (180.0, 100.0, 0.9),
        "right_shoulder": (220.0, 100.0, 0.9),
        "left_hip": (185.0, 200.0, 0.9),
        "right_hip": (215.0, 200.0, 0.9),
        "left_knee": (185.0, 280.0, 0.9),
        "right_knee": (215.0, 280.0, 0.9),
        "left_ankle": (185.0, 360.0, 0.9),
        "right_ankle": (215.0, 360.0, 0.9),
    }
    p1 = _person_from_dict(base, bbox=[170.0, 80.0, 230.0, 370.0])

    # Translate by (+300, +150) and scale by 2x
    scaled = {
        k: (x * 2.0 + 300.0, y * 2.0 + 150.0, c)
        for k, (x, y, c) in base.items()
    }
    p2 = _person_from_dict(scaled, bbox=[640.0, 310.0, 760.0, 890.0])

    norm1, mask1, scale1 = normalize_person_keypoints(p1)
    norm2, mask2, scale2 = normalize_person_keypoints(p2)

    assert np.array_equal(mask1, mask2)
    assert scale2 == pytest.approx(scale1 * 2.0, rel=1e-4)
    assert np.allclose(norm1[mask1], norm2[mask2], atol=1e-4)


def test_geometry_extractor_handles_missing_and_low_confidence_joints() -> None:
    # Only torso + one low-confidence knee
    p = _person_from_dict(
        {
            "nose": (200.0, 60.0, 0.9),
            "left_shoulder": (180.0, 100.0, 0.9),
            "right_shoulder": (220.0, 100.0, 0.9),
            "left_hip": (185.0, 200.0, 0.9),
            "right_hip": (215.0, 200.0, 0.9),
            "left_knee": (185.0, 280.0, 0.1),  # below 0.3 threshold -> invisible
        }
    )
    feats = GeometryExtractor.extract_static(p, frame_height=480)
    assert feats.usable_for_posture is True
    assert feats.torso_angle_from_vertical_deg == pytest.approx(0.0, abs=0.05)
    assert feats.torso_length_px == pytest.approx(100.0, abs=0.05)
    assert feats.mean_knee_angle_deg is None
    assert feats.mean_hip_angle_deg is None
    assert feats.feature_mask["has_torso"] is True
    assert feats.feature_mask["has_knees"] is False
    assert feats.joint_mask["left_knee"] is False
