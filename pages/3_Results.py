"""M6 Streamlit dashboard for inspecting stored jobs, timelines, joint angles, and exports."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.fall_like_detector import FALL_DETECTION_DISCLAIMER
from src.analysis.posture_rules import CAMERA_VIEW_SENSITIVITY_NOTE
from src.application.analysis_service import AnalysisService
from src.config import get_settings
from src.storage.job_store import LocalJobStore
from src.visualization.charts import (
    build_joint_angle_dataframe,
    build_timeline_dataframe,
)

st.set_page_config(
    page_title="Results & Timeline | Human Behavior Analysis",
    page_icon="📊",
    layout="wide",
)

settings = get_settings()
job_store = LocalJobStore(settings.database_path, settings.artifacts_dir)


def _bgr_path_to_rgb(path: Path) -> np.ndarray:
    buf = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to decode image at {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.title("Results, Timeline & Exports")
    st.caption(
        "Inspect locally analyzed image/video jobs from SQLite metadata, filter by track ID, "
        "review posture/activity timelines and joint angles, and export JSON, CSV, or PDF reports."
    )

    jobs = job_store.list_jobs(limit=50)
    if not jobs:
        st.info(
            "No completed jobs stored yet. Run an analysis in **Analyze Image** or **Analyze Video** first."
        )
        return

    job_options = {
        f"{j.job_id} ({j.job_type}, {j.model_name}, {j.created_at_utc[:19]})": j.job_id
        for j in jobs
    }
    labels = list(job_options.keys())
    default_idx = 0
    preferred_id = st.session_state.get("selected_job_id")
    if preferred_id:
        for i, lbl in enumerate(labels):
            if job_options[lbl] == preferred_id:
                default_idx = i
                break

    selected_label = st.selectbox("Select Analyzed Session", options=labels, index=default_idx)
    job_id = job_options[selected_label]
    st.session_state["selected_job_id"] = job_id

    job = job_store.get_job(job_id)
    if job is None:
        st.warning("Selected job no longer exists.")
        return

    json_path = Path(job.json_path)
    if not json_path.is_file():
        st.warning(f"Report JSON missing at `{json_path}`.")
        return
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    # Top telemetry row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Job Type", job.job_type.upper())
    c2.metric("Model / Device", f"{job.model_name} / {job.device}")
    c3.metric("People / Tracks", job.person_count)
    c4.metric(
        "Fall-Like Review Flags",
        job.fall_review_count,
    )

    if job.fall_review_count > 0:
        st.warning(
            f"**{job.fall_review_count} possible fall-like event(s) flagged — review clip.**\n\n"
            f"{FALL_DETECTION_DISCLAIMER}"
        )

    # Media display + overlay/comparison toggle
    st.subheader("Media Preview")
    media_path = Path(job.media_path)
    comp_path = Path(job.comparison_path) if job.comparison_path else None

    if job.job_type == "image":
        view_mode = st.radio(
            "Overlay View",
            options=["Side-by-Side Comparison", "Annotated Output"],
            horizontal=True,
        )
        show_path = comp_path if (view_mode == "Side-by-Side Comparison" and comp_path and comp_path.is_file()) else media_path
        if show_path.is_file():
            st.image(_bgr_path_to_rgb(show_path), width="stretch")
    else:
        tab_vid, tab_key = st.tabs(["Annotated Video", "Side-by-Side Keyframe Preview"])
        with tab_vid:
            if media_path.is_file():
                st.video(str(media_path))
            else:
                st.warning("Annotated video file missing.")
        with tab_key:
            if comp_path and comp_path.is_file():
                st.image(_bgr_path_to_rgb(comp_path), width="stretch")
            else:
                st.info("No comparison keyframe available.")

    # Track selector + Timeline + Joint Angles
    if job.job_type == "video":
        events = payload.get("events", [])
        frames = payload.get("frames", [])
        tel = payload.get("telemetry", {})
        track_ids = tel.get("unique_track_ids", [])

        track_choices = ["All Tracks"] + [f"Track #{tid}" for tid in track_ids]
        chosen_track = st.selectbox("Track Selector", options=track_choices)
        selected_tid: int | None = (
            int(chosen_track.replace("Track #", ""))
            if chosen_track.startswith("Track #")
            else None
        )

        st.subheader("Activity, Posture & Review Timeline")
        tl_df = build_timeline_dataframe(events, track_id=selected_tid)
        if not tl_df.empty:
            tl_df["lane"] = tl_df["track"] + " | " + tl_df["category"]
            chart = (
                alt.Chart(tl_df)
                .mark_bar(height=16)
                .encode(
                    x=alt.X("start_s:Q", title="Start Time (s)"),
                    x2="end_s:Q",
                    y=alt.Y("lane:N", title="Track & Stream"),
                    color=alt.Color("label:N", title="Label"),
                    tooltip=["track", "category", "label", "start_s", "end_s", "score", "source", "severity"],
                )
                .properties(height=max(160, 42 * tl_df["lane"].nunique()))
            )
            st.altair_chart(chart, width="stretch")
            st.dataframe(tl_df, hide_index=True, width="stretch")
        else:
            st.info("No posture, activity, or review events recorded for the selected track.")

        st.subheader("Joint Angles & Torso Orientation Over Time")
        st.caption(CAMERA_VIEW_SENSITIVITY_NOTE)
        ang_df = build_joint_angle_dataframe(frames, track_id=selected_tid)
        if not ang_df.empty:
            if selected_tid is None and ang_df["track_id"].dropna().nunique() > 1:
                first_tid = int(ang_df["track_id"].dropna().iloc[0])
                st.caption(f"Showing joint-angle series for Track #{first_tid}; select a specific track above to switch.")
                ang_df = ang_df[ang_df["track_id"] == first_tid]

            melt_cols = [
                c
                for c in ("torso_angle_deg", "mean_hip_angle_deg", "mean_knee_angle_deg")
                if c in ang_df.columns
            ]
            melted = ang_df.melt(
                id_vars=["timestamp_s"],
                value_vars=melt_cols,
                var_name="Metric",
                value_name="Degrees",
            ).dropna()
            if not melted.empty:
                line_chart = (
                    alt.Chart(melted)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("timestamp_s:Q", title="Time (s)"),
                        y=alt.Y("Degrees:Q", title="Angle (deg)"),
                        color="Metric:N",
                        tooltip=["timestamp_s", "Metric", "Degrees"],
                    )
                    .properties(height=260)
                )
                st.altair_chart(line_chart, width="stretch")
            else:
                st.info("Joint-angle series unavailable due to occluded torso/lower-body landmarks.")
        else:
            st.info("No joint-angle measurements stored for this track.")

        with st.expander("Video Telemetry & Reproducibility Metadata"):
            st.json(
                {
                    "telemetry": tel,
                    "source_video": payload.get("source_video"),
                    "thresholds": payload.get("thresholds"),
                    "model": payload.get("model"),
                }
            )
    else:
        res = payload.get("result", {})
        st.subheader("Image Posture & Joint-Angle Summary")
        st.caption(CAMERA_VIEW_SENSITIVITY_NOTE)
        events = res.get("events", [])
        if events:
            rows = []
            for idx, ev in enumerate(events):
                geom = ev.get("evidence", {}).get("geometry", {})
                rows.append(
                    {
                        "Person": idx + 1,
                        "Posture (Rule)": ev.get("label"),
                        "Heuristic Score": round(float(ev.get("confidence", 0.0)), 3),
                        "Torso Angle (deg)": geom.get("torso_angle_from_vertical_deg"),
                        "Mean Hip (deg)": geom.get("mean_hip_angle_deg"),
                        "Mean Knee (deg)": geom.get("mean_knee_angle_deg"),
                        "Hip-Ankle Norm": geom.get("hip_to_ankle_norm"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # Exports & Deletion
    st.subheader("Exports & Session Cleanup")
    service = AnalysisService(settings=settings)
    e1, e2, e3, e4, e5 = st.columns(5)
    with e1:
        if media_path.is_file():
            mime = "image/png" if job.job_type == "image" else "video/mp4"
            ext = "png" if job.job_type == "image" else "mp4"
            st.download_button(
                "Annotated Media",
                data=media_path.read_bytes(),
                file_name=f"{job.job_id}_annotated.{ext}",
                mime=mime,
            )
    with e2:
        st.download_button(
            "JSON Report",
            data=json_path.read_bytes(),
            file_name=f"{job.job_id}_report.json",
            mime="application/json",
        )
    with e3:
        csv_path = Path(job.csv_path) if job.csv_path else None
        if csv_path and csv_path.is_file():
            st.download_button(
                "CSV Summary",
                data=csv_path.read_bytes(),
                file_name=f"{job.job_id}_summary.csv",
                mime="text/csv",
            )
    with e4:
        pdf_path = Path(job.pdf_path) if job.pdf_path else None
        if pdf_path is None or not pdf_path.is_file():
            if st.button("Build PDF Report"):
                with st.spinner("Generating PDF report..."):
                    pdf_path = service.generate_pdf_report(job.job_id)
                st.rerun()
        if pdf_path and pdf_path.is_file():
            st.download_button(
                "Download PDF",
                data=pdf_path.read_bytes(),
                file_name=f"{job.job_id}_report.pdf",
                mime="application/pdf",
            )
    with e5:
        if st.button("Delete Job", type="secondary"):
            service.delete_job_artifacts(job.job_id)
            st.session_state.pop("selected_job_id", None)
            st.success(f"Deleted job `{job.job_id}` and its artifacts.")
            st.rerun()


if __name__ == "__main__":
    main()
