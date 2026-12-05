"""Canonical pose schemas and explicit backend keypoint layout adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

import numpy as np

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO_SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


@dataclass(frozen=True)
class Keypoint:
    """Single 2D keypoint with canonical name, pixel coords, and confidence."""

    name: str
    x: float
    y: float
    confidence: float
    native_index: int
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "confidence": round(float(self.confidence), 4),
            "native_index": int(self.native_index),
            "visible": bool(self.visible),
        }


@dataclass(frozen=True)
class PoseQuality:
    """Summary of keypoint visibility and usability for a single detected person."""

    visible_count: int
    total_count: int
    mean_confidence: float
    min_keypoint_confidence: float
    is_usable: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PersonPose:
    """Canonical representation of a detected person and their 2D pose landmarks."""

    track_id: int | None
    bbox_xyxy: list[float]
    detection_confidence: float
    keypoints: dict[str, Keypoint]
    backend_name: str
    frame_index: int
    timestamp_ms: float
    pose_quality: PoseQuality
    native_layout: str = "coco17"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "detection_confidence": round(float(self.detection_confidence), 4),
            "backend_name": self.backend_name,
            "native_layout": self.native_layout,
            "frame_index": int(self.frame_index),
            "timestamp_ms": round(float(self.timestamp_ms), 2),
            "pose_quality": self.pose_quality.to_dict(),
            "keypoints": {
                name: kp.to_dict() for name, kp in self.keypoints.items()
            },
        }


@dataclass(frozen=True)
class Event:
    """Structured posture, temporal activity, or heuristic event output."""

    track_id: int | None
    label: str
    start_ms: float
    end_ms: float
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    severity: str = "informational"
    model_version: str = "unassigned"
    is_heuristic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "start_ms": round(float(self.start_ms), 2),
            "end_ms": round(float(self.end_ms), 2),
            "confidence": round(float(self.confidence), 4),
            "evidence": self.evidence,
            "severity": self.severity,
            "model_version": self.model_version,
            "is_heuristic": self.is_heuristic,
        }


@dataclass(frozen=True)
class FrameAnalysis:
    """Canonical analysis output for a single image or video frame."""

    frame_index: int
    timestamp_ms: float
    image_width: int
    image_height: int
    persons: list[PersonPose]
    events: list[Event]
    processing_ms: float
    inference_device: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_ms": round(float(self.timestamp_ms), 2),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "processing_ms": round(float(self.processing_ms), 2),
            "inference_device": self.inference_device,
            "model_version": self.model_version,
            "person_count": len(self.persons),
            "persons": [person.to_dict() for person in self.persons],
            "events": [event.to_dict() for event in self.events],
        }


def compute_pose_quality(
    keypoints: dict[str, Keypoint],
    *,
    min_keypoint_confidence: float = 0.3,
    min_visible_keypoints: int = 5,
) -> PoseQuality:
    """Compute visibility and mean confidence over canonical keypoints."""
    total = len(keypoints)
    if total == 0:
        return PoseQuality(
            visible_count=0,
            total_count=0,
            mean_confidence=0.0,
            min_keypoint_confidence=min_keypoint_confidence,
            is_usable=False,
        )
    visible_confs = [kp.confidence for kp in keypoints.values() if kp.visible]
    all_confs = [kp.confidence for kp in keypoints.values()]
    visible_count = len(visible_confs)
    mean_conf = sum(all_confs) / total
    return PoseQuality(
        visible_count=visible_count,
        total_count=total,
        mean_confidence=round(mean_conf, 4),
        min_keypoint_confidence=min_keypoint_confidence,
        is_usable=visible_count >= min_visible_keypoints,
    )


def coco17_to_canonical_keypoints(
    raw_keypoints: Sequence[Sequence[float]],
    *,
    min_keypoint_confidence: float = 0.3,
) -> dict[str, Keypoint]:
    """Map native 17x3 COCO (x, y, confidence) coordinates to named canonical keypoints."""
    if len(raw_keypoints) != len(COCO_KEYPOINT_NAMES):
        raise ValueError(
            f"Expected {len(COCO_KEYPOINT_NAMES)} COCO keypoints, received {len(raw_keypoints)}"
        )

    mapped: dict[str, Keypoint] = {}
    for idx, name in enumerate(COCO_KEYPOINT_NAMES):
        point = raw_keypoints[idx]
        if len(point) < 2:
            raise ValueError(
                f"Keypoint index {idx} ({name}) must have at least (x, y); got {point}"
            )
        x = float(point[0])
        y = float(point[1])
        conf = float(point[2]) if len(point) >= 3 else 1.0
        # Ultralytics sets (0, 0, 0) for undetected joints.
        visible = conf >= min_keypoint_confidence and (x > 0.0 or y > 0.0)
        mapped[name] = Keypoint(
            name=name,
            x=x,
            y=y,
            confidence=max(0.0, min(1.0, conf)),
            native_index=idx,
            visible=visible,
        )
    return mapped


MEDIAPIPE33_TO_COCO17_INDEX_MAP: tuple[tuple[str, int], ...] = (
    ("nose", 0),
    ("left_eye", 2),
    ("right_eye", 5),
    ("left_ear", 7),
    ("right_ear", 8),
    ("left_shoulder", 11),
    ("right_shoulder", 12),
    ("left_elbow", 13),
    ("right_elbow", 14),
    ("left_wrist", 15),
    ("right_wrist", 16),
    ("left_hip", 23),
    ("right_hip", 24),
    ("left_knee", 25),
    ("right_knee", 26),
    ("left_ankle", 27),
    ("right_ankle", 28),
)


def mediapipe33_to_canonical_keypoints(
    landmarks: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
    min_keypoint_confidence: float = 0.3,
) -> dict[str, Keypoint]:
    """Explicitly map MediaPipe 33 normalized landmarks to canonical 17 body keypoints."""
    if len(landmarks) < 29:
        raise ValueError(
            f"Expected 33 MediaPipe pose landmarks, received {len(landmarks)}"
        )

    mapped: dict[str, Keypoint] = {}
    for canonical_name, mp_idx in MEDIAPIPE33_TO_COCO17_INDEX_MAP:
        lm = landmarks[mp_idx]
        x = float(lm.x) * float(image_width)
        y = float(lm.y) * float(image_height)
        vis = getattr(lm, "visibility", None)
        pres = getattr(lm, "presence", None)
        conf_vals = [float(v) for v in (vis, pres) if v is not None]
        conf = min(conf_vals) if conf_vals else 1.0
        conf = max(0.0, min(1.0, conf))
        in_bounds = 0.0 <= float(lm.x) <= 1.0 and 0.0 <= float(lm.y) <= 1.0
        visible = conf >= min_keypoint_confidence and in_bounds
        mapped[canonical_name] = Keypoint(
            name=canonical_name,
            x=x,
            y=y,
            confidence=conf,
            native_index=mp_idx,
            visible=visible,
        )
    return mapped


CANONICAL_JOINT_ORDER: tuple[str, ...] = COCO_KEYPOINT_NAMES


def normalize_person_keypoints(
    person: PersonPose,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize a PersonPose into translation- and scale-invariant body coordinates.

    Centers at hip midpoint (falling back to shoulder midpoint or bbox center) and divides
    by torso length (falling back to bounding-box height). Invalid/invisible joints are
    zeroed in the output coordinate array and flagged False in valid_mask.

    Returns:
        (coords_norm [17, 2], valid_mask [17], scale_px)
    """
    coords = np.zeros((len(CANONICAL_JOINT_ORDER), 2), dtype=np.float32)
    mask = np.zeros((len(CANONICAL_JOINT_ORDER),), dtype=bool)

    for idx, name in enumerate(CANONICAL_JOINT_ORDER):
        kp = person.keypoints.get(name)
        if kp is not None and kp.visible and math.isfinite(kp.x) and math.isfinite(kp.y):
            coords[idx, 0] = float(kp.x)
            coords[idx, 1] = float(kp.y)
            mask[idx] = True

    def _midpoint(idx_a: int, idx_b: int) -> np.ndarray | None:
        if mask[idx_a] and mask[idx_b]:
            return 0.5 * (coords[idx_a] + coords[idx_b])
        if mask[idx_a]:
            return coords[idx_a].copy()
        if mask[idx_b]:
            return coords[idx_b].copy()
        return None

    l_sh = CANONICAL_JOINT_ORDER.index("left_shoulder")
    r_sh = CANONICAL_JOINT_ORDER.index("right_shoulder")
    l_hip = CANONICAL_JOINT_ORDER.index("left_hip")
    r_hip = CANONICAL_JOINT_ORDER.index("right_hip")

    sh_mid = _midpoint(l_sh, r_sh)
    hip_mid = _midpoint(l_hip, r_hip)

    if hip_mid is not None:
        origin = hip_mid
    elif sh_mid is not None:
        origin = sh_mid
    else:
        x1, y1, x2, y2 = person.bbox_xyxy
        origin = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)

    bbox_h = max(1.0, float(person.bbox_xyxy[3] - person.bbox_xyxy[1]))
    scale = bbox_h * 0.45
    if sh_mid is not None and hip_mid is not None:
        torso_len = float(np.linalg.norm(sh_mid - hip_mid))
        if torso_len >= 4.0:
            scale = torso_len
    scale = max(1.0, scale)

    normalized = np.zeros_like(coords)
    normalized[mask] = (coords[mask] - origin) / scale
    return normalized, mask, float(scale)
