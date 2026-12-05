"""Structured JSON, CSV summary, and concise PDF report builders."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fpdf import FPDF

from src.pose.schema import FrameAnalysis


def _pdf_safe(text: Any) -> str:
    """Convert text safely for built-in Latin-1 PDF fonts."""
    s = str(text)
    s = (
        s.replace("—", "--")
        .replace("–", "-")
        .replace("°", " deg")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return s.encode("latin-1", "replace").decode("latin-1")


def build_image_json_payload(
    *,
    job_id: str,
    frame_analysis: FrameAnalysis,
    model_metadata: dict[str, Any],
    thresholds: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a reproducible JSON report for a single analyzed image."""
    return {
        "schema_version": "1.0.0",
        "job_id": job_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "image_pose",
        "score_disclaimer": (
            "Detection and keypoint confidences are uncalibrated model scores, "
            "not calibrated probabilities or medical/diagnostic findings."
        ),
        "model": model_metadata,
        "thresholds": thresholds,
        "source": source_metadata,
        "result": frame_analysis.to_dict(),
    }


def build_video_json_payload(
    *,
    job_id: str,
    cancelled: bool,
    model_metadata: dict[str, Any],
    thresholds: dict[str, Any],
    source_video: dict[str, Any],
    telemetry: dict[str, Any],
    frames: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a reproducible JSON report for an analyzed video clip."""
    return {
        "schema_version": "1.0.0",
        "job_id": job_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "video_pose",
        "cancelled": bool(cancelled),
        "score_disclaimer": (
            "Detection and keypoint confidences are uncalibrated model scores, "
            "not calibrated probabilities or medical/diagnostic findings."
        ),
        "model": model_metadata,
        "thresholds": thresholds,
        "source_video": source_video,
        "telemetry": telemetry,
        "frames": frames,
        "events": events or [],
    }


def save_json_report(payload: dict[str, Any], output_path: Path) -> Path:
    """Atomically write a JSON report to disk."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".tmp_{dest.stem}_{os.getpid()}.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(dest)
    return dest


def export_events_csv(json_payload: dict[str, Any], output_path: Path) -> Path:
    """Export an interpretable CSV summary of detected events/posture snapshots."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".tmp_{dest.stem}_{os.getpid()}.csv")

    job_id = str(json_payload.get("job_id", ""))
    analysis_type = str(json_payload.get("analysis_type", ""))
    if analysis_type == "image_pose":
        events = json_payload.get("result", {}).get("events", [])
    else:
        events = json_payload.get("events", [])

    fieldnames = [
        "job_id",
        "analysis_type",
        "track_id",
        "category",
        "label",
        "start_ms",
        "end_ms",
        "duration_ms",
        "score",
        "severity",
        "is_heuristic",
        "model_version",
        "notes",
    ]
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            evidence = ev.get("evidence", {})
            start_ms = float(ev.get("start_ms", 0.0))
            end_ms = float(ev.get("end_ms", start_ms))
            category = str(
                evidence.get(
                    "category",
                    "posture" if analysis_type == "image_pose" else "unknown",
                )
            )
            notes = ""
            if "matched_cues" in evidence:
                notes = "; ".join(str(c) for c in evidence["matched_cues"])
            elif "reason" in evidence:
                notes = str(evidence["reason"])
            writer.writerow(
                {
                    "job_id": job_id,
                    "analysis_type": analysis_type,
                    "track_id": ev.get("track_id"),
                    "category": category,
                    "label": ev.get("label"),
                    "start_ms": round(start_ms, 2),
                    "end_ms": round(end_ms, 2),
                    "duration_ms": round(max(0.0, end_ms - start_ms), 2),
                    "score": round(float(ev.get("confidence", 0.0)), 4),
                    "severity": ev.get("severity", "informational"),
                    "is_heuristic": bool(ev.get("is_heuristic", True)),
                    "model_version": ev.get("model_version", "unknown"),
                    "notes": notes,
                }
            )

    tmp_path.replace(dest)
    return dest


def build_pdf_report(
    json_payload: dict[str, Any],
    output_path: Path,
    *,
    preview_image_path: Path | None = None,
    chart_image_paths: list[Path] | None = None,
) -> Path:
    """Generate a concise, reproducible PDF summary report for an analyzed job."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".tmp_{dest.stem}_{os.getpid()}.pdf")

    job_id = str(json_payload.get("job_id", "unknown"))
    analysis_type = str(json_payload.get("analysis_type", "unknown"))
    generated = str(json_payload.get("generated_at_utc", ""))
    model_info = json_payload.get("model", {})
    thresholds = json_payload.get("thresholds", {})

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _pdf_safe("Human Behavior Analysis Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        0,
        5,
        _pdf_safe(f"Job ID: {job_id} | Type: {analysis_type} | Generated (UTC): {generated}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Disclaimer Box
    pdf.set_fill_color(245, 245, 248)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, _pdf_safe("Responsible-Use & Uncertainty Notice"), new_x="LMARGIN", new_y="NEXT", fill=True)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(
        pdf.epw,
        4.5,
        _pdf_safe(
            "Local-only analysis. Reported scores are uncalibrated model or heuristic values, "
            "not calibrated probabilities. No identity recognition, emotion inference, or medical/emergency "
            "diagnosis is performed. Any fall-like flag requires human review of the clip."
        ),
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Model & Configuration Summary
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, _pdf_safe("Model & Configuration"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    model_lines = [
        f"Pose Backend: {model_info.get('backend_name')} | Model: {model_info.get('model_name')} | Device: {model_info.get('device')}",
        f"Confidence Threshold: {thresholds.get('conf_threshold')} | Keypoint Threshold: {thresholds.get('min_keypoint_confidence')} | Input Size: {thresholds.get('imgsz')} px",
    ]
    if analysis_type == "video_pose":
        tel = json_payload.get("telemetry", {})
        src = json_payload.get("source_video", {})
        model_lines.append(
            f"Video: {src.get('width')}x{src.get('height')} @ {src.get('fps')} FPS | Duration: {src.get('duration_sec')} s | Preset: {thresholds.get('preset')}"
        )
        model_lines.append(
            f"Telemetry: Read={tel.get('frames_read')}, Inferred={tel.get('frames_inferred')}, Effective FPS={tel.get('effective_processed_fps')}, Fall Review Flags={tel.get('fall_like_review_count', 0)}"
        )
        events = json_payload.get("events", [])
    else:
        res = json_payload.get("result", {})
        model_lines.append(
            f"Image: {res.get('image_width')}x{res.get('image_height')} | People Detected: {res.get('person_count')} | Latency: {res.get('processing_ms')} ms"
        )
        events = res.get("events", [])

    for line in model_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _pdf_safe(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Events / Posture Summary Table
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 6, _pdf_safe("Detected Posture, Activity & Review Events"), new_x="LMARGIN", new_y="NEXT")
    if not events:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, _pdf_safe("No posture, activity, or review events recorded."), new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_font("Helvetica", "B", 8)
        col_w = [18, 22, 56, 26, 20, 22, 26]
        headers = ["Track", "Category", "Label", "Window (s)", "Score", "Severity", "Basis"]
        for w, h in zip(col_w, headers):
            pdf.cell(w, 6, _pdf_safe(h), border=1)
        pdf.ln()

        pdf.set_font("Helvetica", "", 7.5)
        for ev in events[:40]:
            ev_evidence = ev.get("evidence", {})
            cat = str(ev_evidence.get("category", "posture" if analysis_type == "image_pose" else "unknown"))
            s_sec = float(ev.get("start_ms", 0.0)) / 1000.0
            e_sec = float(ev.get("end_ms", 0.0)) / 1000.0
            basis = "Heuristic" if ev.get("is_heuristic", True) else "ST-GCN"
            row_vals = [
                str(ev.get("track_id") if ev.get("track_id") is not None else "-"),
                cat[:12],
                str(ev.get("label", ""))[:32],
                f"{s_sec:.1f}-{e_sec:.1f}",
                f"{float(ev.get('confidence', 0.0)):.2f}",
                str(ev.get("severity", "info"))[:12],
                basis,
            ]
            for w, val in zip(col_w, row_vals):
                pdf.cell(w, 5, _pdf_safe(val), border=1)
            pdf.ln()
        if len(events) > 40:
            pdf.set_font("Helvetica", "I", 8)
            pdf.cell(0, 5, _pdf_safe(f"... truncated ({len(events) - 40} additional events omitted). See CSV/JSON."), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)

    # Embedded Preview & Charts
    if preview_image_path is not None and Path(preview_image_path).is_file():
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 6, _pdf_safe("Visual Preview"), new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(preview_image_path), w=180)
        pdf.ln(3)

    for chart_path in chart_image_paths or []:
        if Path(chart_path).is_file():
            pdf.image(str(chart_path), w=180)
            pdf.ln(2)

    pdf.output(str(tmp_path))
    tmp_path.replace(dest)
    return dest
