"""M2 Streamlit page for streaming video pose inference, telemetry, and MP4/JSON export."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analysis.action_classifier import ActionClassifier
from src.analysis.fall_like_detector import FALL_DETECTION_DISCLAIMER
from src.analysis.posture_rules import CAMERA_VIEW_SENSITIVITY_NOTE
from src.application.analysis_service import AnalysisService, VideoAnalysisResult
from src.application.job_manager import PRESETS, VideoProcessingProgress
from src.config import get_settings
from src.media.validation import MediaValidationError
from src.pose.base import PoseEstimator
from src.pose.mediapipe_pose import MediaPipePoseEstimator
from src.pose.yolo_pose import DEFAULT_YOLO_POSE_MODEL, YoloPoseEstimator
from src.visualization.renderer import RenderOptions

st.set_page_config(
    page_title="Analyze Video | Human Behavior Analysis",
    page_icon="🎬",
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


@st.cache_resource(show_spinner="Loading CompactSTGCN action model...")
def get_cached_action_classifier(
    checkpoint_str: str, confidence_threshold: float, device_choice: str
) -> ActionClassifier:
    clf = ActionClassifier(
        checkpoint_path=Path(checkpoint_str),
        confidence_threshold=confidence_threshold,
        min_valid_frames=settings.action_min_valid_frames,
        device=device_choice,
    )
    clf.load()
    return clf


def _render_sidebar() -> dict:
    st.sidebar.header("Video Processing Settings")

    preset_name = st.sidebar.radio(
        "Processing Preset",
        options=list(PRESETS.keys()),
        index=1,  # Balanced default
        help="Fast samples every 2nd frame at 480px. Balanced runs every frame at 640px.",
    )
    preset = PRESETS[preset_name]
    st.sidebar.caption(preset.description)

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
    )
    device_choice = st.sidebar.selectbox(
        "Compute Device",
        options=["auto", "cuda:0", "cpu"],
        index=0,
    )
    enable_tracking = st.sidebar.checkbox(
        "Enable Within-Video Tracking (ByteTrack)",
        value=True,
        help="Assigns temporary track IDs scoped strictly to this clip.",
    )
    ckpt_exists = settings.action_checkpoint_path.is_file()
    enable_action = st.sidebar.checkbox(
        "Enable Temporal Action Classifier (ST-GCN)",
        value=ckpt_exists,
        disabled=not ckpt_exists,
        help=(
            "Classifies 30-frame skeleton sequences into walking, running, jumping, waving (or unknown)."
            if ckpt_exists
            else "No trained stgcn_actions.pt checkpoint found in models/."
        ),
    )
    action_conf = st.sidebar.slider(
        "Action Score Threshold",
        min_value=0.25,
        max_value=0.90,
        value=float(settings.action_confidence_threshold),
        step=0.05,
        disabled=not (ckpt_exists and enable_action),
    )
    enable_fall_flag = st.sidebar.checkbox(
        "Enable Possible Fall-Like Event Flag",
        value=True,
        disabled=not enable_tracking,
        help="Conservative temporal heuristic for human review only; not a medical or emergency detector.",
    )

    with st.sidebar.expander("Sampling & Threshold Overrides", expanded=False):
        frame_sample = st.slider(
            "Sample 1 of Every N Frames",
            min_value=1,
            max_value=5,
            value=preset.frame_sample,
            step=1,
        )
        imgsz = st.select_slider(
            "Inference Input Size (px)",
            options=[320, 480, 640],
            value=preset.imgsz,
        )
        conf_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.90,
            value=float(settings.default_confidence_threshold),
            step=0.05,
        )
        min_kp_conf = st.slider(
            "Keypoint Visibility Threshold",
            min_value=0.05,
            max_value=0.90,
            value=0.30,
            step=0.05,
        )

    st.sidebar.divider()
    st.sidebar.subheader("Overlay Options")
    draw_boxes = st.sidebar.checkbox("Show Bounding Boxes", value=True)
    draw_skeleton = st.sidebar.checkbox("Show Skeleton Connections", value=True)
    draw_keypoints = st.sidebar.checkbox("Show Keypoints", value=True)
    show_keypoint_names = st.sidebar.checkbox("Show Named Keypoint Labels", value=False)
    show_confidence = st.sidebar.checkbox("Show Confidence Scores", value=True)

    return {
        "preset_name": preset_name,
        "backend": backend,
        "model_name": model_name,
        "device_choice": device_choice,
        "enable_tracking": enable_tracking,
        "enable_action": enable_action,
        "action_conf": action_conf,
        "enable_fall_flag": enable_fall_flag,
        "frame_sample": frame_sample,
        "imgsz": imgsz,
        "conf_threshold": conf_threshold,
        "min_kp_conf": min_kp_conf,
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
        raise RuntimeError(f"Failed to decode preview image at {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.title("Analyze Video — Streaming Pose Estimation")
    st.caption(
        "Upload an MP4, AVI, or MOV clip for incremental frame-by-frame pose analysis, "
        "configurable sampling presets, stage timing telemetry, and browser-playable H.264 export."
    )

    cfg = _render_sidebar()

    uploaded = st.file_uploader(
        "Upload a video clip",
        type=["mp4", "avi", "mov"],
        help=(
            f"Max size: {settings.max_video_size_mb} MB | Max duration: "
            f"{settings.max_video_duration_sec} s. Raw uploads are deleted right after processing."
        ),
    )

    if uploaded is None:
        st.info("Upload an MP4, AVI, or MOV video to run streaming pose analysis.")
        return

    file_bytes = uploaded.getvalue()
    file_sig = hashlib.sha256(file_bytes).hexdigest()[:16]

    run_clicked = st.button("Analyze Video", type="primary")
    active_result: VideoAnalysisResult | None = st.session_state.get("m2_video_result")
    active_sig: str | None = st.session_state.get("m2_video_sig")

    if run_clicked:
        progress_bar = st.progress(0.0, text="Validating video stream and loading model...")
        status_slot = st.empty()
        st.caption(
            "Tip: Use Streamlit's **Stop** button (top-right) to interrupt a long video job."
        )

        def _on_progress(prog: VideoProcessingProgress) -> None:
            if prog.frames_read == 1 or prog.frames_read % 5 == 0 or prog.progress_ratio >= 0.99:
                label = (
                    f"Frames read: {prog.frames_read}"
                    + (
                        f" / ~{prog.total_frames_estimated}"
                        if prog.total_frames_estimated > 0
                        else ""
                    )
                    + f" | Inferred: {prog.frames_inferred} | Effective FPS: {prog.effective_fps:.1f}"
                )
                progress_bar.progress(prog.progress_ratio, text=label)
                status_slot.caption(
                    f"Elapsed: {prog.elapsed_sec:.1f}s | "
                    f"Decode: {prog.decode_ms_total:.0f} ms | "
                    f"Inference: {prog.inference_ms_total:.0f} ms | "
                    f"Render/Encode: {prog.render_ms_total:.0f} ms"
                )

        try:
            estimator = get_cached_estimator(
                cfg["backend"], cfg["model_name"], cfg["device_choice"]
            )
            action_clf = (
                get_cached_action_classifier(
                    str(settings.action_checkpoint_path),
                    cfg["action_conf"],
                    cfg["device_choice"],
                )
                if cfg["enable_action"] and cfg["enable_tracking"]
                else None
            )
            service = AnalysisService(
                settings=settings,
                estimator=estimator,
                action_classifier=action_clf,
            )
            result = service.analyze_video_bytes(
                file_bytes,
                uploaded.name,
                preset_name=cfg["preset_name"],
                frame_sample=cfg["frame_sample"],
                conf_threshold=cfg["conf_threshold"],
                min_keypoint_confidence=cfg["min_kp_conf"],
                imgsz=cfg["imgsz"],
                render_options=cfg["render_options"],
                prefer_h264=True,
                enable_tracking=cfg["enable_tracking"],
                enable_action_recognition=cfg["enable_action"],
                enable_fall_detection=cfg["enable_fall_flag"],
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="Video analysis complete.")
            st.session_state["m2_video_result"] = result
            st.session_state["m2_video_sig"] = file_sig
            active_result = result
            active_sig = file_sig
        except MediaValidationError as exc:
            progress_bar.empty()
            st.error(f"Video validation failed: {exc}")
            return
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Video analysis failed: {exc}")
            return

    if active_result is None or active_sig != file_sig:
        st.info("Adjust preset/thresholds in the sidebar if desired, then click **Analyze Video**.")
        return

    if not active_result.annotated_video_path.is_file():
        st.warning("This job's video artifacts were deleted or empty. Click **Analyze Video** to re-run.")
        return

    vmeta = active_result.video_metadata
    tel = active_result.telemetry

    # Telemetry & metadata summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Effective Processed FPS", f"{tel['effective_processed_fps']:.2f}")
    m2.metric(
        "Frames Read / Inferred",
        f"{tel['frames_read']} / {tel['frames_inferred']}",
    )
    m3.metric("Elapsed Time", f"{tel['elapsed_sec']:.2f} s")
    m4.metric(
        "Device / Raw Deleted",
        f"{tel['inference_device']} / {'Yes' if active_result.raw_upload_deleted else 'No'}",
    )

    fps_note = f"{vmeta.fps:.2f} FPS" + (" (estimated)" if vmeta.fps_is_estimated else "")
    dur_note = f"{vmeta.duration_sec:.2f} s" if vmeta.duration_sec is not None else "unknown"
    track_ids = tel.get("unique_track_ids", [])
    st.caption(
        f"Job `{active_result.job_id}` | Source: {vmeta.width}x{vmeta.height}, {fps_note}, "
        f"duration ~{dur_note}, codec `{vmeta.codec_fourcc}` | "
        f"Tracker: `{tel.get('tracker_backend', 'n/a')}` (IDs: {track_ids or 'none'}) | "
        f"Encoder: `{tel['encoder_backend']}` | "
        f"Stage totals — Decode: {tel['decode_ms_total']:.0f} ms, "
        f"Inference: {tel['inference_ms_total']:.0f} ms, "
        f"Render/Encode: {tel['render_ms_total']:.0f} ms"
    )

    frames = active_result.json_payload.get("frames", [])
    inferred_frames = [f for f in frames if f.get("inferred")]
    frames_with_people = sum(1 for f in inferred_frames if f.get("person_count", 0) > 0)
    if inferred_frames and frames_with_people == 0:
        st.warning(
            "No people detected in any sampled frame at the current confidence threshold."
        )

    tab_video, tab_preview = st.tabs(["Annotated Video Playback", "Side-by-Side Keyframe Preview"])
    with tab_video:
        st.video(str(active_result.annotated_video_path))
    with tab_preview:
        if (
            active_result.preview_comparison_path is not None
            and active_result.preview_comparison_path.is_file()
        ):
            st.image(_bgr_path_to_rgb(active_result.preview_comparison_path), width="stretch")
        else:
            st.info("No preview comparison frame available for this clip.")

    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        st.download_button(
            "Download MP4",
            data=active_result.annotated_video_path.read_bytes(),
            file_name=f"{active_result.job_id}_annotated.mp4",
            mime="video/mp4",
        )
    with d2:
        st.download_button(
            "Download JSON",
            data=active_result.json_report_path.read_bytes(),
            file_name=f"{active_result.job_id}_video_analysis.json",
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
            st.session_state.pop("m2_video_result", None)
            st.session_state.pop("m2_video_sig", None)
            st.success(f"Deleted artifacts for job `{active_result.job_id}`.")
            st.rerun()

    events = active_result.json_payload.get("events", [])
    fall_events = [ev for ev in events if ev.get("severity") == "review"]
    posture_events = [
        ev for ev in events if ev.get("evidence", {}).get("category") == "posture"
    ]
    action_events = [
        ev for ev in events if ev.get("evidence", {}).get("category") == "action"
    ]

    if fall_events:
        st.warning(
            f"**{len(fall_events)} possible fall-like event(s) flagged — review clip.**\n\n"
            f"{FALL_DETECTION_DISCLAIMER}"
        )
        fall_rows = [
            {
                "Track ID": ev.get("track_id"),
                "Flag": ev.get("label"),
                "Transition Start (s)": round(float(ev.get("start_ms", 0.0)) / 1000.0, 2),
                "Confirmed At (s)": round(float(ev.get("end_ms", 0.0)) / 1000.0, 2),
                "Heuristic Score": round(float(ev.get("confidence", 0.0)), 3),
                "Cues": "; ".join(ev.get("evidence", {}).get("matched_cues", [])),
            }
            for ev in fall_events
        ]
        st.dataframe(pd.DataFrame(fall_rows), hide_index=True, width="stretch")
    if posture_events:
        st.subheader("Tracked Posture Segments (Rule-Based Heuristic)")
        st.caption(CAMERA_VIEW_SENSITIVITY_NOTE)
        event_rows = [
            {
                "Track ID": ev.get("track_id"),
                "Posture Label": ev.get("label"),
                "Start (s)": round(float(ev.get("start_ms", 0.0)) / 1000.0, 2),
                "End (s)": round(float(ev.get("end_ms", 0.0)) / 1000.0, 2),
                "Heuristic Score": round(float(ev.get("confidence", 0.0)), 3),
                "Observations": ev.get("evidence", {}).get("observation_count", 1),
            }
            for ev in posture_events
        ]
        st.dataframe(pd.DataFrame(event_rows), hide_index=True, width="stretch")

    if action_events:
        st.subheader("Temporal Activity Segments (CompactSTGCN Model)")
        st.caption(
            "Model predictions cover {walking, running, jumping, waving} + unknown; "
            "scores are uncalibrated softmax values."
        )
        act_rows = [
            {
                "Track ID": ev.get("track_id"),
                "Activity Label": ev.get("label"),
                "Start (s)": round(float(ev.get("start_ms", 0.0)) / 1000.0, 2),
                "End (s)": round(float(ev.get("end_ms", 0.0)) / 1000.0, 2),
                "Model Score": round(float(ev.get("confidence", 0.0)), 3),
                "Windows": ev.get("evidence", {}).get("observation_count", 1),
            }
            for ev in action_events
        ]
        st.dataframe(pd.DataFrame(act_rows), hide_index=True, width="stretch")

    with st.expander("Video Telemetry & Sampled Frame Summary"):
        st.json(
            {
                "job_id": active_result.job_id,
                "source_video": active_result.json_payload.get("source_video"),
                "telemetry": tel,
                "inferred_frames_with_people": f"{frames_with_people}/{len(inferred_frames)}",
            }
        )


if __name__ == "__main__":
    main()
