"""M1 Streamlit page for single-image 2D pose estimation and keypoint inspection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.posture_rules import CAMERA_VIEW_SENSITIVITY_NOTE
from src.application.analysis_service import AnalysisService, ImageAnalysisResult
from src.config import get_settings
from src.media.validation import MediaValidationError
from src.pose.base import PoseEstimator
from src.pose.mediapipe_pose import MediaPipePoseEstimator
from src.pose.yolo_pose import DEFAULT_YOLO_POSE_MODEL, YoloPoseEstimator
from src.visualization.renderer import RenderOptions

st.set_page_config(
    page_title="Analyze Image | Human Behavior Analysis",
    page_icon="🖼️",
    layout="wide",
)

settings = get_settings()


@st.cache_resource(show_spinner="Loading pose model...")
def get_cached_estimator(
    backend: str, model_name: str, device_choice: str
) -> PoseEstimator:
    if backend == "MediaPipe Pose Landmarker (Optional)":
        est: PoseEstimator = MediaPipePoseEstimator(models_dir=settings.models_dir)
    else:
        est = YoloPoseEstimator(
            model_name=model_name,
            models_dir=settings.models_dir,
        )
    est.load(device_choice)
    return est


def _render_sidebar() -> dict:
    st.sidebar.header("Pose Inference Settings")
    backend = st.sidebar.selectbox(
        "Pose Backend",
        options=["Ultralytics YOLO Pose", "MediaPipe Pose Landmarker (Optional)"],
        index=0,
    )
    model_name = st.sidebar.selectbox(
        "YOLO Nano Pose Checkpoint",
        options=[DEFAULT_YOLO_POSE_MODEL, "yolo11n-pose.pt", "yolov8n-pose.pt"],
        index=0,
        disabled=(backend != "Ultralytics YOLO Pose"),
        help="Ultralytics weights are stored inside the gitignored models/ directory (AGPL-3.0).",
    )
    device_choice = st.sidebar.selectbox(
        "Compute Device",
        options=["auto", "cuda:0", "cpu"],
        index=0,
    )
    conf_threshold = st.sidebar.slider(
        "Detection Confidence Threshold",
        min_value=0.05,
        max_value=0.90,
        value=float(settings.default_confidence_threshold),
        step=0.05,
    )
    min_kp_conf = st.sidebar.slider(
        "Keypoint Visibility Threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.30,
        step=0.05,
    )
    imgsz = st.sidebar.select_slider(
        "Inference Input Size (px)",
        options=[320, 480, 640],
        value=int(settings.default_inference_size),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Overlay Options")
    draw_boxes = st.sidebar.checkbox("Show Bounding Boxes", value=True)
    draw_skeleton = st.sidebar.checkbox("Show Skeleton Connections", value=True)
    draw_keypoints = st.sidebar.checkbox("Show Keypoints", value=True)
    show_keypoint_names = st.sidebar.checkbox("Show Named Keypoint Labels", value=False)
    show_confidence = st.sidebar.checkbox("Show Confidence Scores", value=True)

    return {
        "backend": backend,
        "model_name": model_name,
        "device_choice": device_choice,
        "conf_threshold": conf_threshold,
        "min_kp_conf": min_kp_conf,
        "imgsz": imgsz,
        "render_options": RenderOptions(
            draw_boxes=draw_boxes,
            draw_skeleton=draw_skeleton,
            draw_keypoints=draw_keypoints,
            show_keypoint_names=show_keypoint_names,
            show_confidence=show_confidence,
        ),
    }


def _bgr_path_to_rgb(path: Path) -> np.ndarray:
    buf = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to decode output image at {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.title("Analyze Image — 2D Human Pose MVP")
    st.caption(
        "Upload a JPG, JPEG, or PNG image to detect people, estimate 17 COCO body keypoints, "
        "inspect landmark visibility, and export annotated PNG + JSON."
    )

    cfg = _render_sidebar()

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help=f"Maximum allowed file size: {settings.max_image_size_mb} MB. Raw uploads are deleted right after processing.",
    )

    if uploaded is None:
        st.info("Upload a JPG, JPEG, or PNG image to run local pose inference.")
        return

    file_bytes = uploaded.getvalue()
    file_sig = (
        hashlib.sha256(file_bytes).hexdigest()[:16],
        cfg["backend"],
        cfg["model_name"],
        cfg["device_choice"],
        cfg["conf_threshold"],
        cfg["min_kp_conf"],
        cfg["imgsz"],
        cfg["render_options"],
    )

    run_clicked = st.button("Run Pose Analysis", type="primary")
    active_result: ImageAnalysisResult | None = st.session_state.get("m1_result")
    active_sig = st.session_state.get("m1_result_sig")

    if run_clicked or active_result is None or active_sig != file_sig:
        try:
            estimator = get_cached_estimator(
                cfg["backend"], cfg["model_name"], cfg["device_choice"]
            )
            service = AnalysisService(settings=settings, estimator=estimator)
            with st.spinner("Running local pose estimation..."):
                result = service.analyze_image_bytes(
                    file_bytes,
                    uploaded.name,
                    conf_threshold=cfg["conf_threshold"],
                    min_keypoint_confidence=cfg["min_kp_conf"],
                    imgsz=cfg["imgsz"],
                    render_options=cfg["render_options"],
                )
            st.session_state["m1_result"] = result
            st.session_state["m1_result_sig"] = file_sig
            active_result = result
        except MediaValidationError as exc:
            st.error(f"Validation failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Pose analysis failed: {exc}")
            return

    assert active_result is not None
    fa = active_result.frame_analysis

    if not active_result.annotated_image_path.exists():
        st.warning("This job's artifacts were deleted. Click 'Run Pose Analysis' to re-run.")
        return

    # Telemetry & privacy summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People Detected", len(fa.persons))
    c2.metric("Inference Latency", f"{fa.processing_ms:.1f} ms")
    c3.metric("Device", fa.inference_device)
    c4.metric(
        "Raw Upload Deleted",
        "Yes" if active_result.raw_upload_deleted else "No",
    )

    st.caption(
        f"Job ID: `{active_result.job_id}` | Model: `{fa.model_version}` | "
        "Scores are uncalibrated model confidences."
    )

    if len(fa.persons) == 0:
        st.warning(
            "No people detected at the current confidence threshold. "
            "Try lowering the detection confidence threshold in the sidebar or checking image framing."
        )
    elif any(not p.pose_quality.is_usable for p in fa.persons):
        st.warning(
            "One or more detections have low keypoint visibility (marked '[low quality]'). "
            "Downstream joint measurements on partial/occluded poses may be unreliable."
        )

    view_mode = st.radio(
        "Preview Mode",
        options=["Side-by-Side Comparison", "Annotated Only"],
        horizontal=True,
    )
    img_path = (
        active_result.comparison_image_path
        if view_mode == "Side-by-Side Comparison"
        else active_result.annotated_image_path
    )
    st.image(_bgr_path_to_rgb(img_path), width="stretch")

    # Download & cleanup controls
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        st.download_button(
            "Download PNG",
            data=active_result.annotated_image_path.read_bytes(),
            file_name=f"{active_result.job_id}_annotated.png",
            mime="image/png",
        )
    with d2:
        st.download_button(
            "Download JSON",
            data=active_result.json_report_path.read_bytes(),
            file_name=f"{active_result.job_id}_keypoints.json",
            mime="application/json",
        )
    with d3:
        st.download_button(
            "Download CSV",
            data=active_result.csv_report_path.read_bytes(),
            file_name=f"{active_result.job_id}_summary.csv",
            mime="text/csv",
        )
    with d4:
        st.session_state["selected_job_id"] = active_result.job_id
        st.page_link("pages/3_Results.py", label="Open in Results", icon="📊")
    with d5:
        if st.button("Delete Job", type="secondary"):
            service = AnalysisService(settings=settings)
            service.delete_job_artifacts(active_result.job_id)
            st.session_state.pop("m1_result", None)
            st.session_state.pop("m1_result_sig", None)
            st.success(f"Deleted artifacts for job `{active_result.job_id}`.")
            st.rerun()

    # Per-person posture rules, joint angles & visibility breakdown
    if fa.persons:
        st.subheader("Posture Snapshot, Joint Angles & Landmark Visibility")
        st.caption(CAMERA_VIEW_SENSITIVITY_NOTE)
        events_by_idx = {
            ev.evidence.get("person_index"): ev
            for ev in fa.events
            if "person_index" in ev.evidence
        }
        for idx, person in enumerate(fa.persons):
            q = person.pose_quality
            status_label = "Usable" if q.is_usable else "Low Quality / Partial"
            ev = events_by_idx.get(idx)
            posture_str = (
                f" | Posture (heuristic): {ev.label} ({ev.confidence:.2f})"
                if ev is not None
                else ""
            )
            with st.expander(
                f"Person #{idx + 1} — Det Score: {person.detection_confidence:.2f} | "
                f"Visible Keypoints: {q.visible_count}/{q.total_count} ({status_label}){posture_str}",
                expanded=(idx == 0),
            ):
                if ev is not None:
                    geom = ev.evidence.get("geometry", {})
                    posture_info = ev.evidence.get("posture", {})
                    a1, a2, a3, a4 = st.columns(4)
                    a1.metric("Posture (Rule)", posture_info.get("label", "unknown"))
                    a2.metric(
                        "Torso Angle",
                        f"{geom['torso_angle_from_vertical_deg']}°"
                        if geom.get("torso_angle_from_vertical_deg") is not None
                        else "N/A",
                    )
                    a3.metric(
                        "Mean Hip Angle",
                        f"{geom['mean_hip_angle_deg']}°"
                        if geom.get("mean_hip_angle_deg") is not None
                        else "N/A",
                    )
                    a4.metric(
                        "Mean Knee Angle",
                        f"{geom['mean_knee_angle_deg']}°"
                        if geom.get("mean_knee_angle_deg") is not None
                        else "N/A",
                    )
                    st.json(
                        {
                            "posture_evidence": posture_info.get("evidence"),
                            "geometry_angles_and_scales": {
                                k: geom.get(k)
                                for k in (
                                    "left_elbow_angle_deg",
                                    "right_elbow_angle_deg",
                                    "left_shoulder_angle_deg",
                                    "right_shoulder_angle_deg",
                                    "left_hip_angle_deg",
                                    "right_hip_angle_deg",
                                    "left_knee_angle_deg",
                                    "right_knee_angle_deg",
                                    "torso_length_px",
                                    "hip_to_ankle_norm",
                                )
                            },
                        }
                    )
                rows = [
                    {
                        "Index": kp.native_index,
                        "Keypoint": kp.name,
                        "X (px)": round(kp.x, 1),
                        "Y (px)": round(kp.y, 1),
                        "Score": round(kp.confidence, 3),
                        "Visible": kp.visible,
                    }
                    for kp in person.keypoints.values()
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Raw JSON Payload"):
        st.json(active_result.json_payload)


if __name__ == "__main__":
    main()
