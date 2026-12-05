"""M6 Streamlit Settings, Storage Cleanup, Diagnostics, and About/Licensing page."""

from __future__ import annotations

import streamlit as st

from scripts.diagnose_environment import collect_diagnostics
from src.analysis.fall_like_detector import FALL_DETECTION_DISCLAIMER
from src.analysis.posture_rules import CAMERA_VIEW_SENSITIVITY_NOTE
from src.config import get_settings
from src.storage.job_store import LocalJobStore

st.set_page_config(
    page_title="Settings & About | Human Behavior Analysis",
    page_icon="⚙️",
    layout="wide",
)

settings = get_settings()
job_store = LocalJobStore(settings.database_path, settings.artifacts_dir)


def main() -> None:
    st.title("Settings, Diagnostics & About")
    st.caption(
        "Inspect active model/runtime diagnostics, configured thresholds, local artifact storage, "
        "licensing obligations, and documented limitations."
    )

    col_cfg, col_diag = st.columns(2)

    with col_cfg:
        st.subheader("Active Configuration")
        st.json(
            {
                "app_env": settings.app_env,
                "device_preference": settings.device,
                "max_image_size_mb": settings.max_image_size_mb,
                "max_video_size_mb": settings.max_video_size_mb,
                "max_video_duration_sec": settings.max_video_duration_sec,
                "default_inference_size_px": settings.default_inference_size,
                "default_confidence_threshold": settings.default_confidence_threshold,
                "action_window_size": settings.action_window_size,
                "action_confidence_threshold": settings.action_confidence_threshold,
                "action_checkpoint_exists": settings.action_checkpoint_path.is_file(),
                "delete_raw_uploads_after_processing": settings.delete_raw_uploads_after_processing,
            }
        )

    with col_diag:
        st.subheader("Environment & Hardware")
        diag = collect_diagnostics(settings.project_root)
        st.json(diag)

    st.divider()
    st.subheader("Local Storage & Privacy Cleanup")
    stats = job_store.storage_stats()
    s1, s2, s3 = st.columns(3)
    s1.metric("Stored Sessions", stats["job_count"])
    s2.metric("Artifact Storage", f"{stats['artifact_size_mb']} MB")
    s3.metric(
        "Raw Upload Retention",
        "Disabled (Auto-Deleted)" if settings.delete_raw_uploads_after_processing else "Enabled",
    )
    st.caption(f"SQLite metadata database: `{stats['database_path']}`")

    if stats["job_count"] > 0:
        if st.button("Delete All Stored Jobs & Artifacts", type="secondary"):
            removed = job_store.cleanup_all(remove_files=True)
            st.session_state.pop("selected_job_id", None)
            st.session_state.pop("m1_result", None)
            st.session_state.pop("m2_video_result", None)
            st.success(f"Removed {removed} stored session(s) and cleaned artifact folders.")
            st.rerun()

    st.divider()
    st.subheader("Licenses, Safety Boundaries & Known Limitations")
    st.markdown(
        f"""
- **Third-Party Licenses:**
  - **Ultralytics YOLO Pose (`yolo26n-pose.pt`):** Uses **AGPL-3.0** or commercial Enterprise licensing. Do not redistribute as unrestricted proprietary software without reviewing Ultralytics' license terms.
  - **MediaPipe Pose Landmarker (optional secondary backend):** Licensed under **Apache-2.0**.
  - **PyTorch / OpenCV / Streamlit / fpdf2 / imageio-ffmpeg:** Respect respective open-source licenses.
  - **HMDB51 Skeleton Annotations:** Used strictly for academic/portfolio training and evaluation; subject to original dataset terms.
- **Safety Boundaries:**
  - Uploaded images and videos only (no live webcam or surveillance feeds).
  - No face recognition, cross-video identity tracking, emotion inference, demographic inference, or personality analysis.
  - {FALL_DETECTION_DISCLAIMER}
- **Technical Limitations:**
  - {CAMERA_VIEW_SENSITIVITY_NOTE}
  - Within-video ByteTrack / IoU IDs are temporary and may switch under heavy occlusion or rapid crossing.
  - Temporal ST-GCN activity recognition is bounded to `{{walking, running, jumping, waving}}` plus `unknown` (`64.41%` accuracy / `0.6335` macro-F1 on HMDB51-Split1 held-out clips); scores are uncalibrated.
        """
    )


if __name__ == "__main__":
    main()
