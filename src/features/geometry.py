"""Geometric joint-angle, normalized distance, and quality-mask feature extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.pose.schema import CANONICAL_JOINT_ORDER, Keypoint, PersonPose


def compute_joint_angle_deg(
    point_a: tuple[float, float],
    vertex_b: tuple[float, float],
    point_c: tuple[float, float],
) -> float | None:
    """Compute interior angle (in degrees, [0, 180]) at vertex_b between BA and BC."""
    ax, ay = point_a
    bx, by = vertex_b
    cx, cy = point_c
    if not all(math.isfinite(v) for v in (ax, ay, bx, by, cx, cy)):
        return None

    ba = np.array([ax - bx, ay - by], dtype=np.float64)
    bc = np.array([cx - bx, cy - by], dtype=np.float64)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cos_theta = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_clipped = float(np.clip(cos_theta, -1.0, 1.0))
    return round(math.degrees(math.acos(cos_clipped)), 2)


def compute_torso_angle_from_vertical_deg(
    shoulder_mid: tuple[float, float],
    hip_mid: tuple[float, float],
) -> float | None:
    """Compute angle [0, 180] between hip->shoulder vector and image vertical-up (0, -1)."""
    sx, sy = shoulder_mid
    hx, hy = hip_mid
    if not all(math.isfinite(v) for v in (sx, sy, hx, hy)):
        return None

    torso_vec = np.array([sx - hx, sy - hy], dtype=np.float64)
    norm = float(np.linalg.norm(torso_vec))
    if norm < 1e-6:
        return None

    # Image coordinates have +y downward, so upright vertical is (0, -1).
    vertical_up = np.array([0.0, -1.0], dtype=np.float64)
    cos_theta = float(np.dot(torso_vec, vertical_up) / norm)
    cos_clipped = float(np.clip(cos_theta, -1.0, 1.0))
    return round(math.degrees(math.acos(cos_clipped)), 2)


def _valid_pt(kp: Keypoint | None) -> tuple[float, float] | None:
    if kp is None or not kp.visible:
        return None
    if not (math.isfinite(kp.x) and math.isfinite(kp.y)):
        return None
    return (float(kp.x), float(kp.y))


def _midpoint_pt(
    kp_a: Keypoint | None, kp_b: Keypoint | None
) -> tuple[float, float] | None:
    pt_a = _valid_pt(kp_a)
    pt_b = _valid_pt(kp_b)
    if pt_a is not None and pt_b is not None:
        return (0.5 * (pt_a[0] + pt_b[0]), 0.5 * (pt_a[1] + pt_b[1]))
    return pt_a or pt_b


def _mean_defined(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 2)


@dataclass(frozen=True)
class GeometryFeatures:
    """Interpretable static geometric posture features and quality masks."""

    left_elbow_angle_deg: float | None
    right_elbow_angle_deg: float | None
    left_shoulder_angle_deg: float | None
    right_shoulder_angle_deg: float | None
    left_hip_angle_deg: float | None
    right_hip_angle_deg: float | None
    left_knee_angle_deg: float | None
    right_knee_angle_deg: float | None
    mean_hip_angle_deg: float | None
    mean_knee_angle_deg: float | None
    torso_angle_from_vertical_deg: float | None

    torso_length_px: float | None
    bbox_width_px: float
    bbox_height_px: float
    bbox_aspect_ratio: float
    hip_center_y_px: float | None
    hip_center_y_frame_norm: float | None
    hip_to_ankle_norm: float | None

    left_wrist_above_shoulder: bool | None
    right_wrist_above_shoulder: bool | None

    joint_mask: dict[str, bool]
    feature_mask: dict[str, bool]
    usable_for_posture: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_elbow_angle_deg": self.left_elbow_angle_deg,
            "right_elbow_angle_deg": self.right_elbow_angle_deg,
            "left_shoulder_angle_deg": self.left_shoulder_angle_deg,
            "right_shoulder_angle_deg": self.right_shoulder_angle_deg,
            "left_hip_angle_deg": self.left_hip_angle_deg,
            "right_hip_angle_deg": self.right_hip_angle_deg,
            "left_knee_angle_deg": self.left_knee_angle_deg,
            "right_knee_angle_deg": self.right_knee_angle_deg,
            "mean_hip_angle_deg": self.mean_hip_angle_deg,
            "mean_knee_angle_deg": self.mean_knee_angle_deg,
            "torso_angle_from_vertical_deg": self.torso_angle_from_vertical_deg,
            "torso_length_px": self.torso_length_px,
            "bbox_width_px": round(self.bbox_width_px, 2),
            "bbox_height_px": round(self.bbox_height_px, 2),
            "bbox_aspect_ratio": round(self.bbox_aspect_ratio, 3),
            "hip_center_y_px": (
                round(self.hip_center_y_px, 2)
                if self.hip_center_y_px is not None
                else None
            ),
            "hip_center_y_frame_norm": (
                round(self.hip_center_y_frame_norm, 4)
                if self.hip_center_y_frame_norm is not None
                else None
            ),
            "hip_to_ankle_norm": (
                round(self.hip_to_ankle_norm, 3)
                if self.hip_to_ankle_norm is not None
                else None
            ),
            "left_wrist_above_shoulder": self.left_wrist_above_shoulder,
            "right_wrist_above_shoulder": self.right_wrist_above_shoulder,
            "feature_mask": dict(self.feature_mask),
            "usable_for_posture": self.usable_for_posture,
        }


class GeometryExtractor:
    """Compute scale-normalized distances, joint angles, and quality masks."""

    @staticmethod
    def extract_static(
        person: PersonPose,
        *,
        frame_height: int | None = None,
    ) -> GeometryFeatures:
        kps = person.keypoints
        joint_mask = {
            name: (_valid_pt(kps.get(name)) is not None)
            for name in CANONICAL_JOINT_ORDER
        }

        def angle_of(a_name: str, b_name: str, c_name: str) -> float | None:
            pa = _valid_pt(kps.get(a_name))
            pb = _valid_pt(kps.get(b_name))
            pc = _valid_pt(kps.get(c_name))
            if pa is None or pb is None or pc is None:
                return None
            return compute_joint_angle_deg(pa, pb, pc)

        l_elbow = angle_of("left_shoulder", "left_elbow", "left_wrist")
        r_elbow = angle_of("right_shoulder", "right_elbow", "right_wrist")
        l_shoulder = angle_of("left_hip", "left_shoulder", "left_elbow")
        r_shoulder = angle_of("right_hip", "right_shoulder", "right_elbow")
        l_hip = angle_of("left_shoulder", "left_hip", "left_knee")
        r_hip = angle_of("right_shoulder", "right_hip", "right_knee")
        l_knee = angle_of("left_hip", "left_knee", "left_ankle")
        r_knee = angle_of("right_hip", "right_knee", "right_ankle")

        mean_hip = _mean_defined([l_hip, r_hip])
        mean_knee = _mean_defined([l_knee, r_knee])

        sh_mid = _midpoint_pt(kps.get("left_shoulder"), kps.get("right_shoulder"))
        hip_mid = _midpoint_pt(kps.get("left_hip"), kps.get("right_hip"))
        ankle_mid = _midpoint_pt(kps.get("left_ankle"), kps.get("right_ankle"))

        torso_angle = (
            compute_torso_angle_from_vertical_deg(sh_mid, hip_mid)
            if sh_mid is not None and hip_mid is not None
            else None
        )

        torso_length_px: float | None = None
        if sh_mid is not None and hip_mid is not None:
            dist = math.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1])
            if dist >= 1e-6:
                torso_length_px = round(dist, 2)

        x1, y1, x2, y2 = person.bbox_xyxy
        bbox_w = max(1.0, float(x2 - x1))
        bbox_h = max(1.0, float(y2 - y1))
        bbox_aspect = bbox_w / bbox_h

        scale = torso_length_px if (torso_length_px is not None and torso_length_px >= 4.0) else (0.45 * bbox_h)
        scale = max(1.0, scale)

        hip_y_px = hip_mid[1] if hip_mid is not None else None
        hip_y_frame_norm = (
            (hip_y_px / float(frame_height))
            if (hip_y_px is not None and frame_height is not None and frame_height > 0)
            else None
        )
        hip_to_ankle_norm = (
            ((ankle_mid[1] - hip_mid[1]) / scale)
            if (hip_mid is not None and ankle_mid is not None)
            else None
        )

        def _wrist_above(wrist_name: str, shoulder_name: str) -> bool | None:
            pw = _valid_pt(kps.get(wrist_name))
            ps = _valid_pt(kps.get(shoulder_name))
            if pw is None or ps is None:
                return None
            return pw[1] < ps[1]

        l_wrist_up = _wrist_above("left_wrist", "left_shoulder")
        r_wrist_up = _wrist_above("right_wrist", "right_shoulder")

        feature_mask = {
            "has_torso": torso_angle is not None and torso_length_px is not None,
            "has_hips": mean_hip is not None,
            "has_knees": mean_knee is not None,
            "has_ankles": ankle_mid is not None,
            "has_elbows": (l_elbow is not None or r_elbow is not None),
        }
        usable = bool(person.pose_quality.is_usable and feature_mask["has_torso"])

        return GeometryFeatures(
            left_elbow_angle_deg=l_elbow,
            right_elbow_angle_deg=r_elbow,
            left_shoulder_angle_deg=l_shoulder,
            right_shoulder_angle_deg=r_shoulder,
            left_hip_angle_deg=l_hip,
            right_hip_angle_deg=r_hip,
            left_knee_angle_deg=l_knee,
            right_knee_angle_deg=r_knee,
            mean_hip_angle_deg=mean_hip,
            mean_knee_angle_deg=mean_knee,
            torso_angle_from_vertical_deg=torso_angle,
            torso_length_px=torso_length_px,
            bbox_width_px=bbox_w,
            bbox_height_px=bbox_h,
            bbox_aspect_ratio=bbox_aspect,
            hip_center_y_px=hip_y_px,
            hip_center_y_frame_norm=hip_y_frame_norm,
            hip_to_ankle_norm=hip_to_ankle_norm,
            left_wrist_above_shoulder=l_wrist_up,
            right_wrist_above_shoulder=r_wrist_up,
            joint_mask=joint_mask,
            feature_mask=feature_mask,
            usable_for_posture=usable,
        )
