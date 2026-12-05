"""Aggregate frame-level predictions into contiguous timestamped Event segments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.pose.schema import Event


@dataclass
class _OpenSegment:
    track_id: int | None
    label: str
    start_ms: float
    end_ms: float
    scores: list[float]
    evidence: dict[str, Any]
    severity: str
    model_version: str
    is_heuristic: bool
    observation_count: int = 1


class EventAggregator:
    """Merges consecutive matching labels per track into compact Event intervals."""

    def __init__(self, *, max_gap_ms: float = 500.0) -> None:
        self.max_gap_ms = max_gap_ms
        self._open_by_track: dict[tuple[int | None, str], _OpenSegment] = {}
        self._completed: list[Event] = []

    def add_observation(
        self,
        *,
        track_id: int | None,
        label: str,
        timestamp_ms: float,
        confidence: float,
        evidence: dict[str, Any] | None = None,
        severity: str = "informational",
        model_version: str = "posture_rules_v1",
        is_heuristic: bool = True,
        category: str = "posture",
    ) -> None:
        key = (track_id, category)
        existing = self._open_by_track.get(key)

        if existing is not None:
            within_gap = (timestamp_ms - existing.end_ms) <= self.max_gap_ms
            if existing.label == label and within_gap:
                existing.end_ms = max(existing.end_ms, timestamp_ms)
                existing.scores.append(float(confidence))
                existing.observation_count += 1
                return
            self._close_segment(key, existing)

        self._open_by_track[key] = _OpenSegment(
            track_id=track_id,
            label=label,
            start_ms=timestamp_ms,
            end_ms=timestamp_ms,
            scores=[float(confidence)],
            evidence=dict(evidence or {}),
            severity=severity,
            model_version=model_version,
            is_heuristic=is_heuristic,
        )

    def _close_segment(self, key: tuple[int | None, str], seg: _OpenSegment) -> None:
        mean_conf = sum(seg.scores) / max(1, len(seg.scores))
        ev_evidence = {
            **seg.evidence,
            "observation_count": seg.observation_count,
            "category": key[1],
        }
        self._completed.append(
            Event(
                track_id=seg.track_id,
                label=seg.label,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                confidence=mean_conf,
                evidence=ev_evidence,
                severity=seg.severity,
                model_version=seg.model_version,
                is_heuristic=seg.is_heuristic,
            )
        )

    def finalize(self) -> list[Event]:
        for key, seg in list(self._open_by_track.items()):
            self._close_segment(key, seg)
        self._open_by_track.clear()
        return sorted(
            self._completed,
            key=lambda e: (e.start_ms, e.track_id if e.track_id is not None else -1),
        )
