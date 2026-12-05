"""Transparent geometry/rule-based static posture classification.

Camera-view sensitivity:
2D keypoint angles depend on camera viewpoint. Side views expose true hip/knee flexion,
whereas frontal views foreshorten knees and hips (partially mitigated via normalized
hip-to-ankle vertical span). Occluded lower bodies return 'unknown' rather than guessing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.features.geometry import GeometryExtractor, GeometryFeatures
from src.pose.schema import PersonPose

CAMERA_VIEW_SENSITIVITY_NOTE = (
    "2D posture rules are sensitive to camera viewpoint and occlusion; "
    "frontal views foreshorten hip/knee angles and incomplete lower-body views return 'unknown'."
)

POSTURE_RULE_VERSION = "posture_rules_v1"


@dataclass(frozen=True)
class PostureRuleConfig:
    """Configurable geometric thresholds for standing, sitting, and bending rules."""

    standing_max_torso_angle_deg: float = 25.0
    standing_min_knee_angle_deg: float = 148.0
    standing_min_hip_angle_deg: float = 145.0
    standing_min_hip_to_ankle_norm: float = 1.32

    sitting_max_torso_angle_deg: float = 35.0
    sitting_max_knee_angle_deg: float = 135.0
    sitting_max_hip_angle_deg: float = 135.0
    sitting_max_hip_to_ankle_norm: float = 1.30

    bending_min_torso_angle_deg: float = 32.0
    bending_max_torso_angle_deg: float = 115.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PostureAssessment:
    """Static posture verdict with heuristic score, rule evidence, and quality status."""

    label: str
    score: float
    is_usable: bool
    evidence: dict[str, Any]
    camera_view_note: str = CAMERA_VIEW_SENSITIVITY_NOTE
    rule_version: str = POSTURE_RULE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "is_usable": self.is_usable,
            "evidence": self.evidence,
            "camera_view_note": self.camera_view_note,
            "rule_version": self.rule_version,
        }


def classify_posture_from_features(
    features: GeometryFeatures,
    *,
    config: PostureRuleConfig | None = None,
) -> PostureAssessment:
    """Classify a single frame's GeometryFeatures into standing/sitting/bending/unknown."""
    cfg = config or PostureRuleConfig()
    torso = features.torso_angle_from_vertical_deg
    knee = features.mean_knee_angle_deg
    hip = features.mean_hip_angle_deg
    hip_ankle = features.hip_to_ankle_norm

    base_evidence: dict[str, Any] = {
        "torso_angle_from_vertical_deg": torso,
        "mean_hip_angle_deg": hip,
        "mean_knee_angle_deg": knee,
        "hip_to_ankle_norm": round(hip_ankle, 3) if hip_ankle is not None else None,
        "feature_mask": dict(features.feature_mask),
    }

    if not features.usable_for_posture or torso is None:
        return PostureAssessment(
            label="unknown",
            score=0.0,
            is_usable=False,
            evidence={**base_evidence, "reason": "insufficient_visible_torso_or_pose_quality"},
        )

    if torso > cfg.bending_max_torso_angle_deg:
        return PostureAssessment(
            label="unknown",
            score=0.25,
            is_usable=True,
            evidence={
                **base_evidence,
                "reason": "torso_angle_exceeds_upright_and_bending_bounds",
                "threshold_max_bending_torso_deg": cfg.bending_max_torso_angle_deg,
            },
        )

    # 1) Bending: pronounced forward/lateral torso inclination
    if torso >= cfg.bending_min_torso_angle_deg:
        # Score increases cleanly from 0.65 at threshold toward 0.90 around 65 deg.
        span = max(1.0, 65.0 - cfg.bending_min_torso_angle_deg)
        score = min(0.92, 0.65 + 0.25 * min(1.0, (torso - cfg.bending_min_torso_angle_deg) / span))
        return PostureAssessment(
            label="bending",
            score=score,
            is_usable=True,
            evidence={
                **base_evidence,
                "rule": "torso_angle >= bending_min_torso_angle_deg",
                "threshold_min_bending_torso_deg": cfg.bending_min_torso_angle_deg,
            },
        )

    # Require at least one lower-body joint cue so waist-up portraits do not overclaim.
    if knee is None and hip is None and hip_ankle is None:
        return PostureAssessment(
            label="unknown",
            score=0.0,
            is_usable=False,
            evidence={
                **base_evidence,
                "reason": "lower_body_occluded_cannot_distinguish_standing_from_sitting",
            },
        )

    # 2) Sitting: flexed knee/hip angles or compressed vertical hip-to-ankle span
    sitting_cues: list[str] = []
    if knee is not None and knee <= cfg.sitting_max_knee_angle_deg:
        sitting_cues.append(f"mean_knee_angle ({knee} deg) <= {cfg.sitting_max_knee_angle_deg}")
    if hip is not None and hip <= cfg.sitting_max_hip_angle_deg:
        sitting_cues.append(f"mean_hip_angle ({hip} deg) <= {cfg.sitting_max_hip_angle_deg}")
    if hip_ankle is not None and hip_ankle <= cfg.sitting_max_hip_to_ankle_norm:
        sitting_cues.append(
            f"hip_to_ankle_norm ({hip_ankle:.2f}) <= {cfg.sitting_max_hip_to_ankle_norm}"
        )

    if sitting_cues and torso <= cfg.sitting_max_torso_angle_deg:
        score = min(0.90, 0.60 + 0.10 * len(sitting_cues))
        return PostureAssessment(
            label="sitting",
            score=score,
            is_usable=True,
            evidence={**base_evidence, "matched_cues": sitting_cues},
        )

    # 3) Standing: upright torso + extended legs/hips
    if torso <= cfg.standing_max_torso_angle_deg:
        standing_cues: list[str] = [
            f"torso_angle ({torso} deg) <= {cfg.standing_max_torso_angle_deg}"
        ]
        if knee is not None and knee < cfg.standing_min_knee_angle_deg:
            return PostureAssessment(
                label="unknown",
                score=0.35,
                is_usable=True,
                evidence={**base_evidence, "reason": "ambiguous_intermediate_knee_flexion"},
            )
        if hip is not None and hip < cfg.standing_min_hip_angle_deg:
            return PostureAssessment(
                label="unknown",
                score=0.35,
                is_usable=True,
                evidence={**base_evidence, "reason": "ambiguous_intermediate_hip_flexion"},
            )

        if knee is not None:
            standing_cues.append(
                f"mean_knee_angle ({knee} deg) >= {cfg.standing_min_knee_angle_deg}"
            )
        if hip is not None:
            standing_cues.append(
                f"mean_hip_angle ({hip} deg) >= {cfg.standing_min_hip_angle_deg}"
            )
        if hip_ankle is not None and hip_ankle >= cfg.standing_min_hip_to_ankle_norm:
            standing_cues.append(
                f"hip_to_ankle_norm ({hip_ankle:.2f}) >= {cfg.standing_min_hip_to_ankle_norm}"
            )

        if len(standing_cues) >= 2:
            score = min(0.92, 0.62 + 0.08 * len(standing_cues))
            return PostureAssessment(
                label="standing",
                score=score,
                is_usable=True,
                evidence={**base_evidence, "matched_cues": standing_cues},
            )

    return PostureAssessment(
        label="unknown",
        score=0.30,
        is_usable=True,
        evidence={**base_evidence, "reason": "thresholds_inconclusive"},
    )


def assess_person_posture(
    person: PersonPose,
    *,
    frame_height: int | None = None,
    config: PostureRuleConfig | None = None,
) -> tuple[GeometryFeatures, PostureAssessment]:
    """Extract GeometryFeatures and evaluate static posture rules for a PersonPose."""
    features = GeometryExtractor.extract_static(person, frame_height=frame_height)
    assessment = classify_posture_from_features(features, config=config)
    return features, assessment
