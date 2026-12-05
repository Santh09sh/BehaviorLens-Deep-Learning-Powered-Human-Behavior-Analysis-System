"""Conservative multi-cue temporal heuristic for flagging possible fall-like events.

IMPORTANT: This module implements a rule-based temporal heuristic using 2D pose
cues (torso orientation change, normalized hip-centre drop, bounding-box aspect
shift, and low/still post-transition persistence). It is NOT a medical device,
clinical fall detector, or guaranteed emergency alert system.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from src.features.geometry import GeometryFeatures
from src.pose.schema import Event, PersonPose

FALL_LIKE_EVENT_LABEL = "possible fall-like event — review clip"
FALL_DETECTOR_VERSION = "fall_heuristic_v1"
FALL_DETECTION_DISCLAIMER = (
    "Heuristic flag only — not a medical, clinical, or guaranteed emergency detector. "
    "Always review the clip."
)


@dataclass(frozen=True)
class FallLikeConfig:
    """Configurable thresholds, persistence, debounce, and cooldown settings."""

    upright_max_torso_angle_deg: float = 35.0
    horizontal_min_torso_angle_deg: float = 52.0
    horizontal_min_bbox_aspect: float = 1.15
    min_torso_angle_change_deg: float = 30.0
    min_aspect_change: float = 0.35
    min_hip_drop_norm: float = 0.45

    low_hold_min_torso_angle_deg: float = 45.0
    low_hold_min_bbox_aspect: float = 1.05
    max_still_hip_step_norm: float = 0.18

    transition_window_ms: float = 2000.0
    min_persistence_frames: int = 3
    min_persistence_ms: float = 300.0
    cooldown_ms: float = 5000.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _TrackSample:
    timestamp_ms: float
    torso_angle_deg: float
    hip_y_px: float
    scale_px: float
    bbox_aspect: float


@dataclass
class _CandidateState:
    transition_start_ms: float
    candidate_start_ms: float
    base_hip_y_px: float
    base_scale_px: float
    peak_torso_deg: float
    peak_delta_torso_deg: float
    peak_hip_drop_norm: float
    peak_aspect: float
    low_still_count: int
    last_hip_y_px: float


class FallLikeDetector:
    """Per-track temporal state machine flagging possible fall-like transitions."""

    def __init__(self, config: FallLikeConfig | None = None) -> None:
        self.config = config or FallLikeConfig()
        self._history: dict[int, deque[_TrackSample]] = {}
        self._candidates: dict[int, _CandidateState] = {}
        self._last_alert_ms: dict[int, float] = {}

    def reset(self) -> None:
        self._history.clear()
        self._candidates.clear()
        self._last_alert_ms.clear()

    def update(
        self,
        person: PersonPose,
        geometry: GeometryFeatures,
    ) -> Event | None:
        """Process one tracked frame observation; return a review Event if triggered."""
        if person.track_id is None:
            return None

        tid = int(person.track_id)
        ts = float(person.timestamp_ms)
        cfg = self.config

        # Quality gate: require usable pose, torso orientation, and hip height
        if (
            not person.pose_quality.is_usable
            or not geometry.usable_for_posture
            or geometry.torso_angle_from_vertical_deg is None
            or geometry.hip_center_y_px is None
        ):
            return None

        scale_px = (
            float(geometry.torso_length_px)
            if geometry.torso_length_px is not None and geometry.torso_length_px >= 4.0
            else max(10.0, geometry.bbox_height_px * 0.45)
        )
        sample = _TrackSample(
            timestamp_ms=ts,
            torso_angle_deg=float(geometry.torso_angle_from_vertical_deg),
            hip_y_px=float(geometry.hip_center_y_px),
            scale_px=scale_px,
            bbox_aspect=float(geometry.bbox_aspect_ratio),
        )

        hist = self._history.setdefault(tid, deque(maxlen=120))
        hist.append(sample)
        # Drop samples older than transition_window_ms + persistence margin
        cutoff_ms = ts - (cfg.transition_window_ms + 2000.0)
        while hist and hist[0].timestamp_ms < cutoff_ms:
            hist.popleft()

        # Cooldown gate
        last_alert = self._last_alert_ms.get(tid)
        if last_alert is not None and (ts - last_alert) < cfg.cooldown_ms:
            self._candidates.pop(tid, None)
            return None

        cand = self._candidates.get(tid)
        if cand is not None:
            # Check if person recovered back upright -> cancel candidate
            if (
                sample.torso_angle_deg < cfg.upright_max_torso_angle_deg
                and sample.bbox_aspect < cfg.low_hold_min_bbox_aspect
            ):
                self._candidates.pop(tid, None)
                return None

            still_low = (
                sample.torso_angle_deg >= cfg.low_hold_min_torso_angle_deg
                or sample.bbox_aspect >= cfg.low_hold_min_bbox_aspect
            )
            hip_stayed_dropped = (
                (sample.hip_y_px - cand.base_hip_y_px) / max(10.0, cand.base_scale_px)
            ) >= (cfg.min_hip_drop_norm * 0.7)
            hip_step_norm = abs(sample.hip_y_px - cand.last_hip_y_px) / max(
                10.0, cand.base_scale_px
            )
            is_still = hip_step_norm <= cfg.max_still_hip_step_norm

            if still_low and hip_stayed_dropped and is_still:
                cand.low_still_count += 1
                cand.last_hip_y_px = sample.hip_y_px
                cand.peak_torso_deg = max(cand.peak_torso_deg, sample.torso_angle_deg)
                cand.peak_aspect = max(cand.peak_aspect, sample.bbox_aspect)
                cur_drop = (sample.hip_y_px - cand.base_hip_y_px) / max(
                    10.0, cand.base_scale_px
                )
                cand.peak_hip_drop_norm = max(cand.peak_hip_drop_norm, cur_drop)

                elapsed_persist_ms = ts - cand.candidate_start_ms
                if (
                    cand.low_still_count >= cfg.min_persistence_frames
                    and elapsed_persist_ms >= cfg.min_persistence_ms
                ):
                    self._candidates.pop(tid, None)
                    self._last_alert_ms[tid] = ts

                    cues = [
                        f"torso_angle={cand.peak_torso_deg:.1f}deg (delta=+{cand.peak_delta_torso_deg:.1f}deg)",
                        f"hip_drop_norm={cand.peak_hip_drop_norm:.2f}",
                        f"bbox_aspect={cand.peak_aspect:.2f}",
                        f"low_still_persistence={elapsed_persist_ms:.0f}ms ({cand.low_still_count} obs)",
                    ]
                    score = min(
                        0.92,
                        0.55
                        + 0.10 * min(1.0, cand.peak_hip_drop_norm / 0.8)
                        + 0.15 * min(1.0, cand.peak_torso_deg / 85.0)
                        + 0.12 * min(1.0, elapsed_persist_ms / 600.0),
                    )
                    return Event(
                        track_id=tid,
                        label=FALL_LIKE_EVENT_LABEL,
                        start_ms=cand.transition_start_ms,
                        end_ms=ts,
                        confidence=score,
                        evidence={
                            "category": "fall_like_review",
                            "matched_cues": cues,
                            "torso_angle_deg": round(cand.peak_torso_deg, 2),
                            "delta_torso_deg": round(cand.peak_delta_torso_deg, 2),
                            "hip_drop_norm": round(cand.peak_hip_drop_norm, 3),
                            "bbox_aspect_ratio": round(cand.peak_aspect, 3),
                            "persistence_ms": round(elapsed_persist_ms, 1),
                            "observation_count": cand.low_still_count,
                            "disclaimer": FALL_DETECTION_DISCLAIMER,
                        },
                        severity="review",
                        model_version=FALL_DETECTOR_VERSION,
                        is_heuristic=True,
                    )
                return None

            # Moved rapidly again or rose up -> update anchor or expire
            if not still_low or not hip_stayed_dropped:
                self._candidates.pop(tid, None)
            else:
                cand.last_hip_y_px = sample.hip_y_px
                cand.candidate_start_ms = ts
                cand.low_still_count = 1
            return None

        # Look back for a recent upright baseline within transition_window_ms
        upright_baselines = [
            s
            for s in hist
            if (ts - s.timestamp_ms) <= cfg.transition_window_ms
            and s.timestamp_ms < ts
            and s.torso_angle_deg <= cfg.upright_max_torso_angle_deg
        ]
        if not upright_baselines:
            return None

        # Pick the highest (smallest y) upright baseline in the transition window
        base = min(upright_baselines, key=lambda s: s.hip_y_px)
        delta_torso = sample.torso_angle_deg - base.torso_angle_deg
        hip_drop_norm = (sample.hip_y_px - base.hip_y_px) / max(10.0, base.scale_px)
        delta_aspect = sample.bbox_aspect - base.bbox_aspect

        cue_horizontal = (
            sample.torso_angle_deg >= cfg.horizontal_min_torso_angle_deg
            or sample.bbox_aspect >= cfg.horizontal_min_bbox_aspect
        )
        cue_shift = (
            delta_torso >= cfg.min_torso_angle_change_deg
            or delta_aspect >= cfg.min_aspect_change
        )
        cue_hip_drop = hip_drop_norm >= cfg.min_hip_drop_norm

        if cue_horizontal and cue_shift and cue_hip_drop:
            self._candidates[tid] = _CandidateState(
                transition_start_ms=base.timestamp_ms,
                candidate_start_ms=ts,
                base_hip_y_px=base.hip_y_px,
                base_scale_px=base.scale_px,
                peak_torso_deg=sample.torso_angle_deg,
                peak_delta_torso_deg=delta_torso,
                peak_hip_drop_norm=hip_drop_norm,
                peak_aspect=sample.bbox_aspect,
                low_still_count=1,
                last_hip_y_px=sample.hip_y_px,
            )

        return None
