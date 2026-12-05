"""Unit tests for rule-based static posture classification and uncertainty gates."""

from __future__ import annotations

from src.analysis.posture_rules import PostureRuleConfig, assess_person_posture
from tests.test_geometry import _person_from_dict


def test_posture_standing_synthetic_skeleton() -> None:
    standing = _person_from_dict(
        {
            "nose": (200.0, 50.0, 0.95),
            "left_shoulder": (180.0, 100.0, 0.95),
            "right_shoulder": (220.0, 100.0, 0.95),
            "left_hip": (185.0, 200.0, 0.95),
            "right_hip": (215.0, 200.0, 0.95),
            "left_knee": (185.0, 280.0, 0.95),
            "right_knee": (215.0, 280.0, 0.95),
            "left_ankle": (185.0, 360.0, 0.95),
            "right_ankle": (215.0, 360.0, 0.95),
        },
        bbox=[165.0, 40.0, 235.0, 370.0],
    )
    feats, assessment = assess_person_posture(standing, frame_height=480)
    assert assessment.label == "standing"
    assert assessment.is_usable is True
    assert feats.torso_angle_from_vertical_deg == 0.0
    assert feats.mean_knee_angle_deg == 180.0


def test_posture_sitting_side_view_and_frontal_foreshortened() -> None:
    # Side view: upright torso, ~90 deg hip & knee angles
    sitting_side = _person_from_dict(
        {
            "nose": (200.0, 50.0, 0.95),
            "left_shoulder": (195.0, 100.0, 0.95),
            "right_shoulder": (205.0, 100.0, 0.95),
            "left_hip": (195.0, 200.0, 0.95),
            "right_hip": (205.0, 200.0, 0.95),
            "left_knee": (285.0, 200.0, 0.95),
            "right_knee": (295.0, 200.0, 0.95),
            "left_ankle": (285.0, 285.0, 0.95),
            "right_ankle": (295.0, 285.0, 0.95),
        },
        bbox=[180.0, 40.0, 310.0, 295.0],
    )
    _, assess_side = assess_person_posture(sitting_side)
    assert assess_side.label == "sitting"
    assert assess_side.is_usable is True

    # Frontal view: knees foreshortened near hip y-level -> small hip_to_ankle_norm
    sitting_front = _person_from_dict(
        {
            "nose": (200.0, 50.0, 0.95),
            "left_shoulder": (180.0, 100.0, 0.95),
            "right_shoulder": (220.0, 100.0, 0.95),
            "left_hip": (185.0, 200.0, 0.95),
            "right_hip": (215.0, 200.0, 0.95),
            "left_knee": (182.0, 212.0, 0.95),
            "right_knee": (218.0, 212.0, 0.95),
            "left_ankle": (182.0, 295.0, 0.95),
            "right_ankle": (218.0, 295.0, 0.95),
        },
        bbox=[165.0, 40.0, 235.0, 305.0],
    )
    feats_front, assess_front = assess_person_posture(sitting_front)
    assert feats_front.hip_to_ankle_norm is not None and feats_front.hip_to_ankle_norm < 1.2
    assert assess_front.label == "sitting"


def test_posture_bending_and_custom_threshold() -> None:
    # Torso pitched ~50 deg from vertical
    bending = _person_from_dict(
        {
            "nose": (285.0, 110.0, 0.95),
            "left_shoulder": (270.0, 130.0, 0.95),
            "right_shoulder": (280.0, 130.0, 0.95),
            "left_hip": (195.0, 200.0, 0.95),
            "right_hip": (205.0, 200.0, 0.95),
            "left_knee": (195.0, 280.0, 0.95),
            "right_knee": (205.0, 280.0, 0.95),
            "left_ankle": (195.0, 360.0, 0.95),
            "right_ankle": (205.0, 360.0, 0.95),
        }
    )
    feats, assess = assess_person_posture(bending)
    assert feats.torso_angle_from_vertical_deg is not None
    assert feats.torso_angle_from_vertical_deg > 40.0
    assert assess.label == "bending"

    # Raising bending threshold above measured torso angle changes label away from bending
    strict_cfg = PostureRuleConfig(bending_min_torso_angle_deg=70.0)
    _, assess_strict = assess_person_posture(bending, config=strict_cfg)
    assert assess_strict.label != "bending"


def test_posture_unknown_on_occluded_lower_body_and_low_quality() -> None:
    waist_up = _person_from_dict(
        {
            "nose": (200.0, 60.0, 0.95),
            "left_shoulder": (180.0, 100.0, 0.95),
            "right_shoulder": (220.0, 100.0, 0.95),
            "left_hip": (185.0, 200.0, 0.95),
            "right_hip": (215.0, 200.0, 0.95),
        }
    )
    _, assess_waist = assess_person_posture(waist_up)
    assert assess_waist.label == "unknown"
    assert assess_waist.is_usable is False
    assert "lower_body_occluded" in assess_waist.evidence["reason"]

    low_quality = _person_from_dict(
        {
            "left_shoulder": (180.0, 100.0, 0.1),
            "right_shoulder": (220.0, 100.0, 0.1),
            "left_hip": (185.0, 200.0, 0.1),
        }
    )
    _, assess_low = assess_person_posture(low_quality)
    assert assess_low.label == "unknown"
    assert assess_low.is_usable is False
