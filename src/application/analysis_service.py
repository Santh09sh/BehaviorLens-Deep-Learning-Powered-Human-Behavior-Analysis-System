"""Application service coordinating validation, pose inference, tracking, geometry, and exports."""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from src.analysis.action_classifier import ActionClassifier
from src.analysis.event_aggregator import EventAggregator
from src.analysis.fall_like_detector import (
    FALL_LIKE_EVENT_LABEL,
    FallLikeConfig,
    FallLikeDetector,
)
from src.analysis.posture_rules import PostureRuleConfig, assess_person_posture
from src.application.job_manager import PRESET_BALANCED, VideoProcessingProgress
from src.config.settings import AppSettings, get_settings
from src.features.temporal import TemporalBuffer
from src.media.image_io import ImageReader, save_image_atomic
from src.media.validation import VideoMetadata, generate_safe_filename
from src.media.video_io import VideoReader, VideoWriter
from src.pose.base import PoseEstimator
from src.pose.schema import Event, FrameAnalysis, PersonPose
from src.pose.yolo_pose import DEFAULT_YOLO_POSE_MODEL, YoloPoseEstimator
from src.reporting.report_builder import (
    build_image_json_payload,
    build_pdf_report,
    build_video_json_payload,
    export_events_csv,
    save_json_report,
)
from src.storage.job_store import LocalJobStore
from src.tracking.tracker import TrackerAdapter
from src.visualization.charts import (
    render_joint_angles_chart_png,
    render_timeline_chart_png,
)
from src.visualization.renderer import (
    RenderOptions,
    build_side_by_side_comparison,
    draw_poses_on_image,
)

_SAFE_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


@dataclass(frozen=True)
class ImageAnalysisResult:
    """Artifacts and structured inference results produced by analyzing one image."""

    job_id: str
    job_dir: Path
    annotated_image_path: Path
    comparison_image_path: Path
    json_report_path: Path
    csv_report_path: Path
    frame_analysis: FrameAnalysis
    json_payload: dict[str, Any]
    raw_upload_deleted: bool


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Artifacts, telemetry, and structured frame/event outputs for an analyzed video."""

    job_id: str
    job_dir: Path
    annotated_video_path: Path
    preview_comparison_path: Path | None
    json_report_path: Path
    csv_report_path: Path
    video_metadata: VideoMetadata
    telemetry: dict[str, Any]
    json_payload: dict[str, Any]
    cancelled: bool
    raw_upload_deleted: bool


class AnalysisService:
    """Coordinates media validation, model lifecycle, tracking, geometry, and cleanup."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        estimator: PoseEstimator | None = None,
        action_classifier: ActionClassifier | None = None,
        device: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.device_preference = device or self.settings.device
        self._estimator = estimator
        self._action_classifier = action_classifier
        self._job_store: LocalJobStore | None = None
        self._image_reader = ImageReader(
            max_size_mb=self.settings.max_image_size_mb,
            allowed_extensions=self.settings.supported_image_extensions,
        )

    @property
    def job_store(self) -> LocalJobStore:
        if self._job_store is None:
            self._job_store = LocalJobStore(
                self.settings.database_path,
                self.settings.artifacts_dir,
            )
        return self._job_store

    @property
    def action_classifier(self) -> ActionClassifier:
        if self._action_classifier is None:
            clf = ActionClassifier(
                checkpoint_path=self.settings.action_checkpoint_path,
                confidence_threshold=self.settings.action_confidence_threshold,
                min_valid_frames=self.settings.action_min_valid_frames,
                device=self.device_preference,
            )
            clf.load()
            self._action_classifier = clf
        return self._action_classifier

    @property
    def estimator(self) -> PoseEstimator:
        if self._estimator is None:
            est = YoloPoseEstimator(
                model_name=DEFAULT_YOLO_POSE_MODEL,
                models_dir=self.settings.models_dir,
            )
            est.load(self.device_preference)
            self._estimator = est
        return self._estimator

    def _new_job_id(self, prefix: str = "img") -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{stamp}_{uuid4().hex[:8]}"

    def _job_dir(self, job_id: str) -> Path:
        if not _SAFE_JOB_ID_RE.match(job_id):
            raise ValueError(f"Invalid job ID '{job_id}'.")
        return self.settings.artifacts_dir / "jobs" / job_id

    def analyze_image_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        conf_threshold: float | None = None,
        min_keypoint_confidence: float = 0.3,
        imgsz: int | None = None,
        render_options: RenderOptions | None = None,
        posture_config: PostureRuleConfig | None = None,
    ) -> ImageAnalysisResult:
        """Validate uploaded image bytes, run pose + geometry posture analysis, and purge raw upload."""
        conf = (
            float(conf_threshold)
            if conf_threshold is not None
            else self.settings.default_confidence_threshold
        )
        infer_size = int(imgsz) if imgsz is not None else self.settings.default_inference_size

        decoded = self._image_reader.read_bytes(data, filename)
        job_id = self._new_job_id("img")
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        temp_upload_path = job_dir / f"raw_{decoded.safe_filename}"
        raw_upload_deleted = False
        try:
            temp_upload_path.write_bytes(data)

            estimator = self.estimator
            t0 = time.perf_counter()
            persons = estimator.infer_image(
                decoded.image_bgr,
                conf_threshold=conf,
                imgsz=infer_size,
                min_keypoint_confidence=min_keypoint_confidence,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            meta = estimator.metadata()

            events: list[Event] = []
            person_labels: list[str | None] = []
            for idx, person in enumerate(persons):
                geom, assessment = assess_person_posture(
                    person,
                    frame_height=decoded.height,
                    config=posture_config,
                )
                person_labels.append(assessment.label)
                events.append(
                    Event(
                        track_id=person.track_id,
                        label=assessment.label,
                        start_ms=0.0,
                        end_ms=0.0,
                        confidence=assessment.score,
                        evidence={
                            "person_index": idx,
                            "posture": assessment.to_dict(),
                            "geometry": geom.to_dict(),
                        },
                        severity="informational",
                        model_version=assessment.rule_version,
                        is_heuristic=True,
                    )
                )

            frame_analysis = FrameAnalysis(
                frame_index=0,
                timestamp_ms=0.0,
                image_width=decoded.width,
                image_height=decoded.height,
                persons=persons,
                events=events,
                processing_ms=elapsed_ms,
                inference_device=str(meta.get("device", "unknown")),
                model_version=str(meta.get("model_name", "unknown")),
            )

            annotated_bgr = draw_poses_on_image(
                decoded.image_bgr,
                persons,
                options=render_options,
                person_labels=person_labels,
            )
            comparison_bgr = build_side_by_side_comparison(
                decoded.image_bgr,
                annotated_bgr,
            )

            annotated_path = save_image_atomic(
                annotated_bgr, job_dir / "annotated.png"
            )
            comparison_path = save_image_atomic(
                comparison_bgr, job_dir / "comparison.png"
            )

            payload = build_image_json_payload(
                job_id=job_id,
                frame_analysis=frame_analysis,
                model_metadata=meta,
                thresholds={
                    "conf_threshold": conf,
                    "min_keypoint_confidence": min_keypoint_confidence,
                    "imgsz": infer_size,
                    "posture_rules": (posture_config or PostureRuleConfig()).to_dict(),
                },
                source_metadata={
                    "original_extension": decoded.extension,
                    "width": decoded.width,
                    "height": decoded.height,
                    "size_bytes": decoded.size_bytes,
                },
            )
            json_path = save_json_report(payload, job_dir / "keypoints.json")
            csv_path = export_events_csv(payload, job_dir / "summary.csv")
            self.job_store.save_job_from_payload(
                job_id=job_id,
                job_type="image",
                job_dir=job_dir,
                media_path=annotated_path,
                comparison_path=comparison_path,
                json_path=json_path,
                csv_path=csv_path,
                json_payload=payload,
            )
        finally:
            if self.settings.delete_raw_uploads_after_processing and temp_upload_path.exists():
                temp_upload_path.unlink(missing_ok=True)
                raw_upload_deleted = True

        return ImageAnalysisResult(
            job_id=job_id,
            job_dir=job_dir,
            annotated_image_path=annotated_path,
            comparison_image_path=comparison_path,
            json_report_path=json_path,
            csv_report_path=csv_path,
            frame_analysis=frame_analysis,
            json_payload=payload,
            raw_upload_deleted=raw_upload_deleted,
        )

    def analyze_video_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        preset_name: str = PRESET_BALANCED.name,
        frame_sample: int | None = None,
        conf_threshold: float | None = None,
        min_keypoint_confidence: float = 0.3,
        imgsz: int | None = None,
        render_options: RenderOptions | None = None,
        prefer_h264: bool = True,
        enable_tracking: bool = True,
        enable_action_recognition: bool = True,
        enable_fall_detection: bool = True,
        posture_config: PostureRuleConfig | None = None,
        fall_config: FallLikeConfig | None = None,
        progress_callback: Callable[[VideoProcessingProgress], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> VideoAnalysisResult:
        """Stream an uploaded video frame-by-frame, track poses, assess posture/actions, and purge raw upload."""
        safe_name = generate_safe_filename(
            filename,
            self.settings.supported_video_extensions,
            prefix="vid",
        )
        job_id = self._new_job_id("vid")
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        temp_upload_path = job_dir / f"raw_{safe_name}"
        raw_upload_deleted = False
        try:
            temp_upload_path.write_bytes(data)
            return self._analyze_video_internal(
                video_path=temp_upload_path,
                original_filename=filename,
                job_id=job_id,
                job_dir=job_dir,
                preset_name=preset_name,
                frame_sample=frame_sample,
                conf_threshold=conf_threshold,
                min_keypoint_confidence=min_keypoint_confidence,
                imgsz=imgsz,
                render_options=render_options,
                prefer_h264=prefer_h264,
                enable_tracking=enable_tracking,
                enable_action_recognition=enable_action_recognition,
                enable_fall_detection=enable_fall_detection,
                posture_config=posture_config,
                fall_config=fall_config,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                will_delete_raw=self.settings.delete_raw_uploads_after_processing,
            )
        finally:
            if self.settings.delete_raw_uploads_after_processing and temp_upload_path.exists():
                temp_upload_path.unlink(missing_ok=True)
                raw_upload_deleted = True

    def analyze_video_file(
        self,
        path: Path,
        *,
        preset_name: str = PRESET_BALANCED.name,
        frame_sample: int | None = None,
        conf_threshold: float | None = None,
        min_keypoint_confidence: float = 0.3,
        imgsz: int | None = None,
        render_options: RenderOptions | None = None,
        prefer_h264: bool = True,
        enable_tracking: bool = True,
        enable_action_recognition: bool = True,
        enable_fall_detection: bool = True,
        posture_config: PostureRuleConfig | None = None,
        fall_config: FallLikeConfig | None = None,
        progress_callback: Callable[[VideoProcessingProgress], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> VideoAnalysisResult:
        """Stream an existing local video file without mutating or deleting the caller's file."""
        file_path = Path(path)
        job_id = self._new_job_id("vid")
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        return self._analyze_video_internal(
            video_path=file_path,
            original_filename=file_path.name,
            job_id=job_id,
            job_dir=job_dir,
            preset_name=preset_name,
            frame_sample=frame_sample,
            conf_threshold=conf_threshold,
            min_keypoint_confidence=min_keypoint_confidence,
            imgsz=imgsz,
            render_options=render_options,
            prefer_h264=prefer_h264,
            enable_tracking=enable_tracking,
            enable_action_recognition=enable_action_recognition,
            enable_fall_detection=enable_fall_detection,
            posture_config=posture_config,
            fall_config=fall_config,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            will_delete_raw=False,
        )

    def _analyze_video_internal(
        self,
        *,
        video_path: Path,
        original_filename: str,
        job_id: str,
        job_dir: Path,
        preset_name: str,
        frame_sample: int | None,
        conf_threshold: float | None,
        min_keypoint_confidence: float,
        imgsz: int | None,
        render_options: RenderOptions | None,
        prefer_h264: bool,
        enable_tracking: bool,
        enable_action_recognition: bool,
        enable_fall_detection: bool,
        posture_config: PostureRuleConfig | None,
        fall_config: FallLikeConfig | None,
        progress_callback: Callable[[VideoProcessingProgress], None] | None,
        cancel_check: Callable[[], bool] | None,
        will_delete_raw: bool,
    ) -> VideoAnalysisResult:
        conf = (
            float(conf_threshold)
            if conf_threshold is not None
            else self.settings.default_confidence_threshold
        )
        infer_size = int(imgsz) if imgsz is not None else self.settings.default_inference_size
        sample_step = max(1, int(frame_sample) if frame_sample is not None else 1)

        estimator = self.estimator
        model_meta = estimator.metadata()
        action_clf = self.action_classifier if enable_action_recognition else None
        action_meta = (
            action_clf.metadata()
            if action_clf is not None
            else {"loaded": False, "reason": "disabled_by_request"}
        )

        tracker = TrackerAdapter(estimator) if enable_tracking else None
        if tracker is not None:
            tracker.reset()
        tracker_backend = tracker.backend_mode if tracker is not None else "disabled"
        temporal_buffer = TemporalBuffer(window_size=self.settings.action_window_size)
        fall_detector = (
            FallLikeDetector(config=fall_config)
            if (enable_fall_detection and enable_tracking)
            else None
        )
        fall_events: list[Event] = []
        active_fall_highlight_until_ms: dict[int, float] = {}

        reader = VideoReader(
            video_path,
            original_filename=original_filename,
            max_size_mb=self.settings.max_video_size_mb,
            max_duration_sec=self.settings.max_video_duration_sec,
            allowed_extensions=self.settings.supported_video_extensions,
        )

        output_video_path = job_dir / "annotated.mp4"
        preview_path: Path | None = None
        preview_has_person = False
        frames_json: list[dict[str, Any]] = []

        frames_read = 0
        frames_inferred = 0
        decode_ms_total = 0.0
        inference_ms_total = 0.0
        render_ms_total = 0.0
        cancelled = False
        last_persons: list[PersonPose] = []
        last_labels: list[str | None] = []
        last_postures: list[dict[str, Any]] = []
        last_actions: list[dict[str, Any]] = []
        observed_track_ids: set[int] = set()
        encoder_backend = "uninitialized"

        t_job_start = time.perf_counter()
        with reader:
            vmeta = reader.metadata()
            aggregator = EventAggregator(
                max_gap_ms=max(600.0, (sample_step * 2.5 / vmeta.fps) * 1000.0)
            )
            max_duration_ms = float(self.settings.max_video_duration_sec) * 1000.0

            writer = VideoWriter(
                output_video_path,
                width=vmeta.width,
                height=vmeta.height,
                fps=vmeta.fps,
                prefer_h264=prefer_h264,
            )
            with writer:
                encoder_backend = writer.encoder_backend
                while True:
                    if cancel_check is not None and cancel_check():
                        cancelled = True
                        break

                    t_dec0 = time.perf_counter()
                    vframe = reader.read_next()
                    decode_ms_total += (time.perf_counter() - t_dec0) * 1000.0
                    if vframe is None:
                        break

                    if vframe.timestamp_ms > max_duration_ms:
                        break

                    frames_read += 1
                    sampled_for_inference = (vframe.frame_index % sample_step) == 0

                    if sampled_for_inference:
                        t_inf0 = time.perf_counter()
                        if tracker is not None:
                            persons = tracker.track_frame(
                                vframe.image_bgr,
                                frame_index=vframe.frame_index,
                                timestamp_ms=vframe.timestamp_ms,
                                conf_threshold=conf,
                                imgsz=infer_size,
                                min_keypoint_confidence=min_keypoint_confidence,
                            )
                        else:
                            persons = estimator.infer_frame(
                                vframe.image_bgr,
                                frame_index=vframe.frame_index,
                                timestamp_ms=vframe.timestamp_ms,
                                conf_threshold=conf,
                                imgsz=infer_size,
                                min_keypoint_confidence=min_keypoint_confidence,
                            )

                        person_labels: list[str | None] = []
                        frame_postures: list[dict[str, Any]] = []
                        frame_actions: list[dict[str, Any]] = []
                        for p in persons:
                            if p.track_id is not None:
                                observed_track_ids.add(p.track_id)
                            geom, assessment = assess_person_posture(
                                p,
                                frame_height=vmeta.height,
                                config=posture_config,
                            )
                            display_label = assessment.label

                            if p.track_id is not None:
                                temporal_buffer.update(p, geom)
                                if fall_detector is not None:
                                    f_event = fall_detector.update(p, geom)
                                    if f_event is not None:
                                        fall_events.append(f_event)
                                        active_fall_highlight_until_ms[int(p.track_id)] = (
                                            vframe.timestamp_ms + 1500.0
                                        )
                                if action_clf is not None and action_clf.is_loaded:
                                    seq_bundle = temporal_buffer.build_sequence(
                                        p.track_id,
                                        min_keypoint_confidence=min_keypoint_confidence,
                                    )
                                    if seq_bundle is not None:
                                        seq, mask, valid_frames = seq_bundle
                                        act_pred = action_clf.predict(
                                            seq,
                                            mask,
                                            valid_frame_count=valid_frames,
                                        )
                                        frame_actions.append(
                                            {
                                                "track_id": p.track_id,
                                                "action": act_pred.to_dict(),
                                            }
                                        )
                                        if act_pred.reason is None or act_pred.label != "unknown":
                                            if act_pred.label != "unknown":
                                                display_label = f"{assessment.label} | {act_pred.label}"
                                        if valid_frames >= action_clf.min_valid_frames:
                                            aggregator.add_observation(
                                                track_id=p.track_id,
                                                label=act_pred.label,
                                                timestamp_ms=vframe.timestamp_ms,
                                                confidence=act_pred.score,
                                                evidence={
                                                    "scores_by_class": act_pred.scores_by_class,
                                                    "reason": act_pred.reason,
                                                },
                                                severity="informational",
                                                model_version=act_pred.model_version,
                                                is_heuristic=False,
                                                category="action",
                                            )

                            person_labels.append(display_label)
                            frame_postures.append(
                                {
                                    "track_id": p.track_id,
                                    "posture": assessment.to_dict(),
                                    "geometry": geom.to_dict(),
                                }
                            )
                            aggregator.add_observation(
                                track_id=p.track_id,
                                label=assessment.label,
                                timestamp_ms=vframe.timestamp_ms,
                                confidence=assessment.score,
                                evidence={
                                    "torso_angle_from_vertical_deg": geom.torso_angle_from_vertical_deg,
                                    "mean_hip_angle_deg": geom.mean_hip_angle_deg,
                                    "mean_knee_angle_deg": geom.mean_knee_angle_deg,
                                },
                                severity="informational",
                                model_version=assessment.rule_version,
                                is_heuristic=True,
                                category="posture",
                            )

                        temporal_buffer.prune_stale(vframe.timestamp_ms)
                        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                        inference_ms_total += infer_ms
                        frames_inferred += 1
                        last_persons = persons
                        last_labels = person_labels
                        last_postures = frame_postures
                        last_actions = frame_actions
                    else:
                        persons = last_persons
                        person_labels = last_labels
                        frame_postures = last_postures
                        frame_actions = last_actions
                        infer_ms = 0.0

                    active_alerts = {
                        tid
                        for tid, until_ms in active_fall_highlight_until_ms.items()
                        if vframe.timestamp_ms <= until_ms
                    }
                    review_banner = (
                        f"REVIEW: {FALL_LIKE_EVENT_LABEL}" if active_alerts else None
                    )

                    t_ren0 = time.perf_counter()
                    annotated_bgr = draw_poses_on_image(
                        vframe.image_bgr,
                        persons,
                        options=render_options,
                        person_labels=person_labels,
                        alert_track_ids=active_alerts or None,
                        review_banner=review_banner,
                    )
                    writer.write(annotated_bgr)
                    render_ms_total += (time.perf_counter() - t_ren0) * 1000.0

                    if preview_path is None:
                        comp = build_side_by_side_comparison(vframe.image_bgr, annotated_bgr)
                        preview_path = save_image_atomic(comp, job_dir / "preview_comparison.png")
                        preview_has_person = len(persons) > 0
                    elif not preview_has_person and len(persons) > 0:
                        comp = build_side_by_side_comparison(vframe.image_bgr, annotated_bgr)
                        preview_path = save_image_atomic(comp, job_dir / "preview_comparison.png")
                        preview_has_person = True

                    frames_json.append(
                        {
                            "frame_index": vframe.frame_index,
                            "timestamp_ms": round(vframe.timestamp_ms, 2),
                            "inferred": sampled_for_inference,
                            "inference_ms": round(infer_ms, 2),
                            "person_count": len(persons),
                            "persons": [p.to_dict() for p in persons],
                            "postures": frame_postures,
                            "actions": frame_actions,
                        }
                    )

                    if progress_callback is not None:
                        elapsed_now = max(1e-6, time.perf_counter() - t_job_start)
                        est_total = vmeta.frame_count if vmeta.frame_count > 0 else 0
                        ratio = (
                            min(1.0, frames_read / est_total)
                            if est_total > 0
                            else 0.0
                        )
                        progress_callback(
                            VideoProcessingProgress(
                                frames_read=frames_read,
                                frames_inferred=frames_inferred,
                                total_frames_estimated=est_total,
                                elapsed_sec=elapsed_now,
                                effective_fps=frames_read / elapsed_now,
                                decode_ms_total=decode_ms_total,
                                inference_ms_total=inference_ms_total,
                                render_ms_total=render_ms_total,
                                progress_ratio=ratio,
                            )
                        )

                frames_written = writer.frames_written

        if tracker is not None:
            tracker.reset()

        all_events = sorted(
            [*aggregator.finalize(), *fall_events],
            key=lambda e: (e.start_ms, e.track_id if e.track_id is not None else -1),
        )
        events_list = [ev.to_dict() for ev in all_events]
        elapsed_total_sec = max(1e-6, time.perf_counter() - t_job_start)
        telemetry = {
            "preset": preset_name,
            "frames_read": frames_read,
            "frames_inferred": frames_inferred,
            "frames_written": frames_written,
            "elapsed_sec": round(elapsed_total_sec, 3),
            "effective_processed_fps": round(frames_read / elapsed_total_sec, 2),
            "decode_ms_total": round(decode_ms_total, 2),
            "inference_ms_total": round(inference_ms_total, 2),
            "render_ms_total": round(render_ms_total, 2),
            "inference_device": str(model_meta.get("device", "unknown")),
            "encoder_backend": encoder_backend,
            "tracker_backend": tracker_backend,
            "unique_track_ids": sorted(observed_track_ids),
            "fall_like_review_count": len(fall_events),
        }

        payload = build_video_json_payload(
            job_id=job_id,
            cancelled=cancelled,
            model_metadata={**model_meta, "action_classifier": action_meta},
            thresholds={
                "preset": preset_name,
                "frame_sample": sample_step,
                "conf_threshold": conf,
                "min_keypoint_confidence": min_keypoint_confidence,
                "imgsz": infer_size,
                "enable_tracking": enable_tracking,
                "enable_action_recognition": enable_action_recognition,
                "enable_fall_detection": enable_fall_detection,
                "posture_rules": (posture_config or PostureRuleConfig()).to_dict(),
                "fall_rules": (fall_config or FallLikeConfig()).to_dict(),
            },
            source_video=vmeta.to_dict(),
            telemetry=telemetry,
            frames=frames_json,
            events=events_list,
        )
        json_path = save_json_report(payload, job_dir / "video_analysis.json")
        csv_path = export_events_csv(payload, job_dir / "summary.csv")
        self.job_store.save_job_from_payload(
            job_id=job_id,
            job_type="video",
            job_dir=job_dir,
            media_path=output_video_path,
            comparison_path=preview_path,
            json_path=json_path,
            csv_path=csv_path,
            json_payload=payload,
        )

        return VideoAnalysisResult(
            job_id=job_id,
            job_dir=job_dir,
            annotated_video_path=output_video_path,
            preview_comparison_path=preview_path,
            json_report_path=json_path,
            csv_report_path=csv_path,
            video_metadata=vmeta,
            telemetry=telemetry,
            json_payload=payload,
            cancelled=cancelled,
            raw_upload_deleted=will_delete_raw,
        )

    def generate_pdf_report(self, job_id: str, *, track_id: int | None = None) -> Path:
        """Build or refresh a concise PDF report for a stored job."""
        job = self.job_store.get_job(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in LocalJobStore.")
        json_path = Path(job.json_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        job_dir = Path(job.job_dir)

        charts: list[Path] = []
        if job.job_type == "video":
            tl_chart = render_timeline_chart_png(
                payload.get("events", []),
                job_dir / "timeline_chart.png",
                track_id=track_id,
            )
            if tl_chart is not None:
                charts.append(tl_chart)
            ang_chart = render_joint_angles_chart_png(
                payload.get("frames", []),
                job_dir / "joint_angles_chart.png",
                track_id=track_id,
            )
            if ang_chart is not None:
                charts.append(ang_chart)

        preview_path = Path(job.comparison_path) if job.comparison_path else None
        pdf_path = build_pdf_report(
            payload,
            job_dir / "report.pdf",
            preview_image_path=preview_path,
            chart_image_paths=charts,
        )
        self.job_store.update_exports(job_id, pdf_path=pdf_path)
        return pdf_path

    def delete_job_artifacts(self, job_id: str) -> bool:
        """Delete all stored outputs and SQLite metadata for a job ID safely."""
        target = self._job_dir(job_id)
        removed_db = self.job_store.delete_job(job_id, remove_files=True)
        if target.exists():
            shutil.rmtree(target)
            return True
        return removed_db
