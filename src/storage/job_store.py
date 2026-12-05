"""SQLite metadata and result store for completed image and video analysis jobs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class StoredJob:
    """Metadata record for a locally analyzed image or video job."""

    job_id: str
    job_type: str
    created_at_utc: str
    status: str
    model_name: str
    device: str
    person_count: int
    fall_review_count: int
    effective_fps: float | None
    duration_sec: float | None
    job_dir: str
    media_path: str
    comparison_path: str | None
    json_path: str
    csv_path: str | None
    pdf_path: str | None
    summary: dict[str, Any]


class LocalJobStore:
    """Stores job metadata and aggregated events in SQLite; never retains raw media."""

    def __init__(self, database_path: Path, artifacts_dir: Path | None = None) -> None:
        self.database_path = Path(database_path)
        self.artifacts_dir = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else self.database_path.parent
        )
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.database_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    device TEXT NOT NULL,
                    person_count INTEGER NOT NULL DEFAULT 0,
                    fall_review_count INTEGER NOT NULL DEFAULT 0,
                    effective_fps REAL,
                    duration_sec REAL,
                    job_dir TEXT NOT NULL,
                    media_path TEXT NOT NULL,
                    comparison_path TEXT,
                    json_path TEXT NOT NULL,
                    csv_path TEXT,
                    pdf_path TEXT,
                    summary_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    track_id INTEGER,
                    category TEXT NOT NULL,
                    label TEXT NOT NULL,
                    start_ms REAL NOT NULL,
                    end_ms REAL NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    is_heuristic INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_events_job_id ON events(job_id);
                """
            )

    def save_job_from_payload(
        self,
        *,
        job_id: str,
        job_type: str,
        job_dir: Path,
        media_path: Path,
        comparison_path: Path | None,
        json_path: Path,
        json_payload: dict[str, Any],
        csv_path: Path | None = None,
        pdf_path: Path | None = None,
    ) -> None:
        model_info = json_payload.get("model", {})
        created_at = str(json_payload.get("generated_at_utc", ""))

        if job_type == "image":
            res = json_payload.get("result", {})
            events = res.get("events", [])
            person_count = int(res.get("person_count", 0))
            fall_count = sum(1 for e in events if e.get("severity") == "review")
            eff_fps = None
            duration_sec = None
            status = "completed"
            summary = {
                "person_count": person_count,
                "processing_ms": res.get("processing_ms"),
                "posture_labels": [e.get("label") for e in events],
            }
        else:
            tel = json_payload.get("telemetry", {})
            src = json_payload.get("source_video", {})
            events = json_payload.get("events", [])
            track_ids = tel.get("unique_track_ids", [])
            person_count = len(track_ids)
            fall_count = int(tel.get("fall_like_review_count", 0))
            eff_fps = tel.get("effective_processed_fps")
            duration_sec = src.get("duration_sec")
            status = "cancelled" if json_payload.get("cancelled") else "completed"
            summary = {
                "frames_read": tel.get("frames_read"),
                "frames_inferred": tel.get("frames_inferred"),
                "effective_processed_fps": eff_fps,
                "unique_track_ids": track_ids,
                "fall_like_review_count": fall_count,
                "encoder_backend": tel.get("encoder_backend"),
            }

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_id, job_type, created_at_utc, status, model_name, device,
                    person_count, fall_review_count, effective_fps, duration_sec,
                    job_dir, media_path, comparison_path, json_path, csv_path, pdf_path,
                    summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    job_type,
                    created_at,
                    status,
                    str(model_info.get("model_name", "unknown")),
                    str(model_info.get("device", "unknown")),
                    person_count,
                    fall_count,
                    float(eff_fps) if eff_fps is not None else None,
                    float(duration_sec) if duration_sec is not None else None,
                    str(job_dir),
                    str(media_path),
                    str(comparison_path) if comparison_path is not None else None,
                    str(json_path),
                    str(csv_path) if csv_path is not None else None,
                    str(pdf_path) if pdf_path is not None else None,
                    json.dumps(summary),
                ),
            )
            conn.execute("DELETE FROM events WHERE job_id = ?", (job_id,))
            for ev in events:
                ev_evidence = ev.get("evidence", {})
                category = str(
                    ev_evidence.get(
                        "category",
                        "posture" if job_type == "image" else "unknown",
                    )
                )
                conn.execute(
                    """
                    INSERT INTO events (
                        job_id, track_id, category, label, start_ms, end_ms,
                        confidence, severity, is_heuristic, model_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        ev.get("track_id"),
                        category,
                        str(ev.get("label", "unknown")),
                        float(ev.get("start_ms", 0.0)),
                        float(ev.get("end_ms", 0.0)),
                        float(ev.get("confidence", 0.0)),
                        str(ev.get("severity", "informational")),
                        1 if ev.get("is_heuristic", True) else 0,
                        str(ev.get("model_version", "unknown")),
                    ),
                )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> StoredJob:
        return StoredJob(
            job_id=str(row["job_id"]),
            job_type=str(row["job_type"]),
            created_at_utc=str(row["created_at_utc"]),
            status=str(row["status"]),
            model_name=str(row["model_name"]),
            device=str(row["device"]),
            person_count=int(row["person_count"]),
            fall_review_count=int(row["fall_review_count"]),
            effective_fps=row["effective_fps"],
            duration_sec=row["duration_sec"],
            job_dir=str(row["job_dir"]),
            media_path=str(row["media_path"]),
            comparison_path=row["comparison_path"],
            json_path=str(row["json_path"]),
            csv_path=row["csv_path"],
            pdf_path=row["pdf_path"],
            summary=json.loads(row["summary_json"]),
        )

    def list_jobs(self, *, limit: int = 50) -> list[StoredJob]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at_utc DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_job(self, job_id: str) -> StoredJob | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_job(row) if row is not None else None

    def get_job_events(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE job_id = ? ORDER BY start_ms ASC, id ASC",
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_exports(
        self,
        job_id: str,
        *,
        csv_path: Path | None = None,
        pdf_path: Path | None = None,
    ) -> None:
        with self._connect() as conn:
            if csv_path is not None:
                conn.execute(
                    "UPDATE jobs SET csv_path = ? WHERE job_id = ?",
                    (str(csv_path), job_id),
                )
            if pdf_path is not None:
                conn.execute(
                    "UPDATE jobs SET pdf_path = ? WHERE job_id = ?",
                    (str(pdf_path), job_id),
                )

    def delete_job(self, job_id: str, *, remove_files: bool = True) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        with self._connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        if remove_files:
            job_path = Path(job.job_dir)
            if job_path.exists():
                shutil.rmtree(job_path, ignore_errors=True)
        return True

    def cleanup_all(self, *, remove_files: bool = True) -> int:
        jobs = self.list_jobs(limit=1000)
        count = len(jobs)
        with self._connect() as conn:
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM jobs")
        if remove_files:
            jobs_root = self.artifacts_dir / "jobs"
            if jobs_root.exists():
                shutil.rmtree(jobs_root, ignore_errors=True)
        return count

    def storage_stats(self) -> dict[str, Any]:
        jobs = self.list_jobs(limit=1000)
        jobs_root = self.artifacts_dir / "jobs"
        total_bytes = 0
        if jobs_root.exists():
            for p in jobs_root.rglob("*"):
                if p.is_file():
                    total_bytes += p.stat().st_size
        return {
            "job_count": len(jobs),
            "artifact_size_mb": round(total_bytes / (1024 * 1024), 2),
            "database_path": str(self.database_path),
        }
