"""DataFrame builders and static matplotlib chart renderers for timelines and joint angles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_timeline_dataframe(
    events: list[dict[str, Any]],
    *,
    track_id: int | None = None,
) -> pd.DataFrame:
    """Convert serialized Event dicts into a timeline DataFrame filtered optionally by track."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        ev_tid = ev.get("track_id")
        if track_id is not None and ev_tid != track_id:
            continue
        start_ms = float(ev.get("start_ms", 0.0))
        end_ms = float(ev.get("end_ms", start_ms))
        if end_ms <= start_ms:
            end_ms = start_ms + 50.0
        evidence = ev.get("evidence", {})
        category = str(evidence.get("category", "posture"))
        is_heur = bool(ev.get("is_heuristic", True))
        rows.append(
            {
                "track": f"Track #{ev_tid}" if ev_tid is not None else "Unassigned",
                "track_id": ev_tid,
                "category": category,
                "label": str(ev.get("label", "unknown")),
                "start_s": round(start_ms / 1000.0, 3),
                "end_s": round(end_ms / 1000.0, 3),
                "duration_s": round((end_ms - start_ms) / 1000.0, 3),
                "score": round(float(ev.get("confidence", 0.0)), 3),
                "severity": str(ev.get("severity", "informational")),
                "source": "Heuristic" if is_heur else "Model (ST-GCN)",
            }
        )
    return pd.DataFrame(rows)


def build_joint_angle_dataframe(
    frames: list[dict[str, Any]],
    *,
    track_id: int | None = None,
) -> pd.DataFrame:
    """Extract per-frame joint angles and torso tilt for plotting over time."""
    rows: list[dict[str, Any]] = []
    for frame in frames:
        ts_s = round(float(frame.get("timestamp_ms", 0.0)) / 1000.0, 3)
        for p_entry in frame.get("postures", []):
            p_tid = p_entry.get("track_id")
            if track_id is not None and p_tid != track_id:
                continue
            geom = p_entry.get("geometry", {})
            rows.append(
                {
                    "timestamp_s": ts_s,
                    "track_id": p_tid,
                    "torso_angle_deg": geom.get("torso_angle_from_vertical_deg"),
                    "mean_hip_angle_deg": geom.get("mean_hip_angle_deg"),
                    "mean_knee_angle_deg": geom.get("mean_knee_angle_deg"),
                    "left_elbow_angle_deg": geom.get("left_elbow_angle_deg"),
                    "right_elbow_angle_deg": geom.get("right_elbow_angle_deg"),
                    "hip_to_ankle_norm": geom.get("hip_to_ankle_norm"),
                }
            )
    return pd.DataFrame(rows)


def render_timeline_chart_png(
    events: list[dict[str, Any]],
    output_path: Path,
    *,
    track_id: int | None = None,
) -> Path | None:
    """Render a clean horizontal timeline PNG for PDF inclusion."""
    df = build_timeline_dataframe(events, track_id=track_id)
    if df.empty:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["lane"] = df["track"] + " | " + df["category"]
    lanes = list(dict.fromkeys(df["lane"].tolist()))
    lane_y = {name: idx for idx, name in enumerate(lanes)}

    palette = {
        "standing": "#2ca02c",
        "sitting": "#1f77b4",
        "bending": "#ff7f0e",
        "walking": "#17becf",
        "running": "#9467bd",
        "jumping": "#bcbd22",
        "waving": "#e377c2",
        "unknown": "#7f7f7f",
    }

    fig, ax = plt.subplots(figsize=(8.5, max(2.4, 0.55 * len(lanes) + 1.0)))
    for _, row in df.iterrows():
        y = lane_y[row["lane"]]
        lbl = str(row["label"])
        color = "#d62728" if row["severity"] == "review" else palette.get(lbl, "#4c78a8")
        width = max(0.05, float(row["end_s"]) - float(row["start_s"]))
        ax.barh(y, width, left=float(row["start_s"]), height=0.6, color=color, alpha=0.88)

    ax.set_yticks(list(lane_y.values()))
    ax.set_yticklabels(lanes, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_title("Posture, Activity & Review Event Timeline", fontsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def render_joint_angles_chart_png(
    frames: list[dict[str, Any]],
    output_path: Path,
    *,
    track_id: int | None = None,
) -> Path | None:
    """Render torso, hip, and knee angles over time as a PNG for PDF reports."""
    df = build_joint_angle_dataframe(frames, track_id=track_id)
    if df.empty:
        return None

    # If multiple tracks exist and track_id is None, plot the first observed track cleanly.
    if track_id is None and "track_id" in df.columns:
        valid_tids = [t for t in df["track_id"].dropna().unique().tolist()]
        if valid_tids:
            selected_tid = valid_tids[0]
            df = df[df["track_id"] == selected_tid]
            title_suffix = f" (Track #{int(selected_tid)})"
        else:
            title_suffix = ""
    else:
        title_suffix = f" (Track #{track_id})" if track_id is not None else ""

    if df.empty:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    plotted = False
    for col, label in (
        ("torso_angle_deg", "Torso Tilt (deg)"),
        ("mean_hip_angle_deg", "Mean Hip Angle (deg)"),
        ("mean_knee_angle_deg", "Mean Knee Angle (deg)"),
    ):
        sub = df[["timestamp_s", col]].dropna()
        if not sub.empty:
            ax.plot(sub["timestamp_s"], sub[col], marker=".", linewidth=1.5, label=label)
            plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Angle (degrees)", fontsize=9)
    ax.set_title(f"Joint Angles & Torso Orientation{title_suffix}", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
