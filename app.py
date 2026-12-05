"""Streamlit entry point for the Human Behavior Analysis application."""

from __future__ import annotations

import streamlit as st

from scripts.diagnose_environment import collect_diagnostics
from src.config import get_settings
from src.storage.job_store import LocalJobStore

st.set_page_config(
    page_title="Human Behavior Analysis",
    page_icon="🧍",
    layout="wide",
)

settings = get_settings()
job_store = LocalJobStore(settings.database_path, settings.artifacts_dir)


@st.cache_data(ttl=60)
def _cached_diagnostics() -> dict:
    return collect_diagnostics(settings.project_root)


def main() -> None:
    st.title("Human Behavior Analysis")
    st.caption(
        "Local-first computer vision system for uploaded image and video pose analysis."
    )

    st.info(
        "**Scope & Privacy:** Processes uploaded images and videos locally with no external API calls. "
        "Raw uploads are deleted immediately after processing. Outputs represent uncalibrated model scores "
        "and geometric heuristics — never identity recognition, emotion inference, or medical diagnosis."
    )

    col_nav, col_status = st.columns([1.2, 1])

    with col_nav:
        st.subheader("Workspace")
        st.markdown(
            "- **Analyze Image:** Upload JPG/JPEG/PNG files to inspect 2D bounding boxes, "
            "skeletons, joint angles, posture rules, and export PNG/JSON/CSV/PDF.\n"
            "- **Analyze Video:** Upload MP4/AVI/MOV clips for streaming pose inference, "
            "ByteTrack tracking, ST-GCN activity recognition, and fall-like review flags.\n"
            "- **Results & Timeline:** Inspect stored sessions, filter by track ID, view charts, and export reports.\n"
            "- **Settings & About:** View diagnostics, manage storage cleanup, and review licenses/limitations."
        )
        nav1, nav2, nav3, nav4 = st.columns(4)
        with nav1:
            st.page_link("pages/1_Analyze_Image.py", label="Analyze Image", icon="🖼️")
        with nav2:
            st.page_link("pages/2_Analyze_Video.py", label="Analyze Video", icon="🎬")
        with nav3:
            st.page_link("pages/3_Results.py", label="Results", icon="📊")
        with nav4:
            st.page_link("pages/4_Settings.py", label="Settings", icon="⚙️")

    with col_status:
        st.subheader("Local Runtime Status")
        diag = _cached_diagnostics()
        py = diag["python"]
        torch_info = diag["torch"]
        cv_info = diag["opencv"]

        st.write(f"**Python:** {py['version']} ({py['architecture']})")
        st.write(
            f"**PyTorch:** {torch_info.get('version') or 'not installed'} | "
            f"**CUDA:** `{torch_info.get('cuda_available')}`"
        )
        if torch_info.get("devices"):
            dev = torch_info["devices"][0]
            st.write(
                f"**GPU:** {dev['name']} ({dev['total_vram_mb']} MiB VRAM)"
            )
        else:
            st.warning("CUDA GPU unavailable; CPU fallback active.")
        st.write(f"**OpenCV:** {cv_info.get('version') or 'not installed'}")
        ff_info = diag["ffmpeg"]
        ff_label = "imageio-ffmpeg (H.264 ready)" if ff_info["imageio_ffmpeg_available"] else "unavailable (mp4v fallback)"
        st.write(f"**Video Encoder:** {ff_label}")
        st.write(f"**Disk Free:** {diag['disk']['free_gb']} GiB")

    recent_jobs = job_store.list_jobs(limit=5)
    if recent_jobs:
        st.subheader("Recent Local Sessions")
        for job in recent_jobs:
            st.caption(
                f"`{job.job_id}` — **{job.job_type}** | Model: `{job.model_name}` | "
                f"Device: `{job.device}` | People/Tracks: {job.person_count} | "
                f"Fall Flags: {job.fall_review_count} | {job.created_at_utc[:19]}"
            )

    with st.expander("Licensing & Responsible Use"):
        st.markdown(
            "- Ultralytics YOLO packages and weights use **AGPL-3.0** or commercial Enterprise licensing.\n"
            "- No live webcam streaming, face recognition, cross-video re-identification, or medical claims.\n"
            "- Confidence values are uncalibrated model scores and should be interpreted alongside landmark visibility."
        )


if __name__ == "__main__":
    main()
