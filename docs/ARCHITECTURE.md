# System Architecture Document

**Version:** 1.0 | **Project:** Real-Time Computer Vision System for Human Behavior Understanding
**Prepared:** 5 December 2026 | **Target:** Moderate, portfolio-ready implementation

---

## 1. Architecture Decision Summary

- **Platform & Runtime**: Windows 11 local application, Python 3.11 (64-bit) in an external virtual environment (`C:\venvs\human-behavior-analysis` to keep multi-GB CUDA wheels outside OneDrive sync).
- **UI**: Streamlit local web application.
- **Media & Video Playback**: OpenCV media I/O (`cv2`) paired with `imageio-ffmpeg` for browser-compatible H.264 output playback in Streamlit.
- **Inference & Tracking**: PyTorch inference, Ultralytics YOLO pose nano model for primary multi-person pose baseline, ByteTrack for temporary within-video tracking, custom geometric features, and a compact ST-GCN-inspired temporal classifier for M4.
- **Modular Extensions**: MediaPipe Pose Landmarker as an optional lightweight/single-person backend added after the primary MVP works; OpenPose remains a research reference / optional future adapter.

## 2. Hardware-Aware Choices

| User Hardware | Design Implication |
| --- | --- |
| Intel Core i7-14700HX | Strong CPU for decoding, preprocessing, UI, and CPU fallback. |
| NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM | Use CUDA-capable PyTorch; begin with nano pose weights and 640px input; avoid simultaneous large models. |
| 16 GB system RAM | Stream video frame-by-frame; do not cache full videos or huge tensors; use batch size 1. |
| Windows x64 | Use a clean Python 3.11 virtual environment outside OneDrive and verify PyTorch/CUDA compatibility before installing the rest of the stack. |

## 3. Logical Architecture

```text
UI (Streamlit)
  -> Job Controller (AnalysisService / JobManager)
  -> Media Reader (ImageReader / VideoReader)
  -> Pose Backend (PoseEstimator)
  -> Track Association (TrackerAdapter)
  -> Keypoint Normalizer (KeypointSchemaAdapter)
  -> Geometry & Temporal Feature Extractor (GeometryExtractor / TemporalBuffer)
  -> Rule Engine + Temporal Classifier + Fall Detector (PostureRules / ActionClassifier / FallLikeDetector)
  -> Event Aggregator (EventAggregator)
  -> Renderer / Exporter (OverlayRenderer / ReportBuilder)
  -> Results Store (LocalJobStore)
```

| Layer | Module | Responsibility |
| --- | --- | --- |
| Presentation | `app.py`, `pages/` | Upload, settings, progress, annotated preview, timeline, exports. |
| Application | `src/application/` | Validate requests, create job IDs, coordinate pipeline, cancellation, and status. |
| Media | `src/media/` | Decode incrementally, capture FPS/resolution/duration, write browser-playable output. |
| Inference | `src/pose/` | Load model once, infer frame, return standardized person detections and keypoints. |
| Tracking | `src/tracking/` | Associate person detections across frames; temporary IDs scoped to one clip. |
| Normalization | `src/pose/schema.py` | Convert backend-specific layouts into a canonical keypoint schema. |
| Features | `src/features/` | Angles, normalized distances, velocities, temporal windows, and quality masks. |
| Analysis | `src/analysis/` | Rule-based static posture, learned temporal action labels, conservative fall-like flags. |
| Output | `src/visualization/`, `src/reporting/` | Draw skeletons, charts, JSON/CSV/PDF, and annotated media. |
| Storage | `src/storage/job_store.py` | SQLite metadata + per-job output folder; delete raw uploads right after processing. |

## 4. Model Strategy and Trade-Offs

| Option | Strength | Limitation | Decision |
| --- | --- | --- | --- |
| Ultralytics YOLO pose nano | Single model produces person boxes and 17 COCO keypoints; supports tracking workflows. | AGPL-3.0 or Enterprise licensing; must document license boundaries. | Primary multi-person baseline. |
| MediaPipe Pose Landmarker | 33 landmarks; efficient pipeline. | Single-person task by default; multi-person identity association needs extra design. | Optional secondary backend after M1-M3. |
| OpenPose | Multi-person 2D whole-body keypoints (body/foot/hand/face). | Heavy Windows build/dependency overhead. | Research reference / optional future adapter. |
| Compact ST-GCN | Learns spatial & temporal patterns directly from skeleton sequences. | Needs consistent topology, sequence preprocessing, and video-disjoint training data. | M4 deep-learning module (targeting HMDB51 subset or verified local data). |
| PoseC3D | Heatmap-based robustness to pose noise. | Higher preprocessing & compute complexity. | Research extension, not v1 requirement. |

## 5. Canonical Data Contracts

- **`PersonPose`**: `track_id` (optional `int`), `bbox_xyxy` (`[x1, y1, x2, y2]`), `keypoints` (native `K x (x, y, confidence)` plus canonical named keypoint mapping), `backend_name`, `frame_index`, `timestamp_ms`, `pose_quality`. Never silently mix COCO-17 and MediaPipe-33 indices.
- **`FrameAnalysis`**: `frame_index`, `timestamp_ms`, `persons: list[PersonPose]`, `events: list[Event]`, `processing_ms`, `inference_device`.
- **`Event`**: `track_id`, `label`, `start_ms`, `end_ms`, `confidence`, `evidence: {features, rule/model}`, `severity` (`informational` | `review`), `model_version`. Scores are treated as uncalibrated model scores unless calibration is explicitly evaluated.

## 6. Video Processing Sequence

1. Validate file extension, decoder result, file size, and configured duration.
2. OpenCV `VideoCapture` reads metadata; handle missing/invalid FPS safely.
3. Stream one frame at a time; optionally resize for inference and sample every N frames.
4. Run pose inference + temporary within-job tracking.
5. Map backend keypoints to canonical schema and attach timestamp.
6. Compute keypoint visibility/quality; emit `unknown` when required joints are absent.
7. Update per-track rolling temporal buffer and compute normalized geometry/motion features.
8. Run posture rules per frame and temporal classifier on windows; apply smoothing/hysteresis.
9. Aggregate consecutive predictions into timeline segments; debounce fall-like event flags.
10. Render overlays and write video incrementally (H.264 for Streamlit playback); persist compact events/metrics.
11. Finalize report outputs and delete the raw uploaded media immediately; provide a 1-click Delete Job button in UI.

## 7. Repository Structure

```text
human-behavior-analysis/
  app.py
  pages/
    1_Analyze_Image.py
    2_Analyze_Video.py
    3_Results.py
    4_Settings.py
  src/
    config/
      settings.py
    application/
      analysis_service.py
      job_manager.py
    media/
      image_io.py
      video_io.py
      validation.py
    pose/
      base.py
      yolo_pose.py
      mediapipe_pose.py
      schema.py
    tracking/
      tracker.py
    features/
      geometry.py
      temporal.py
    analysis/
      posture_rules.py
      action_classifier.py
      fall_like_detector.py
      event_aggregator.py
    visualization/
      renderer.py
      charts.py
    reporting/
      report_builder.py
    storage/
      job_store.py
  scripts/
    diagnose_environment.py
  training/
    datasets.py
    train_stgcn.py
    evaluate.py
  tests/
  models/        # gitignored downloaded weights
  data/
    samples/     # gitignored except small licensed fixtures
    processed/   # gitignored
  artifacts/     # gitignored outputs & SQLite db
  docs/
    PRD.md
    ARCHITECTURE.md
  requirements.txt
  .env.example
  .gitignore
  README.md
```

## 8. Environment and Deployment

- Use Python 3.11 (64-bit) in an external virtual environment (`C:\venvs\human-behavior-analysis`).
- Install PyTorch with official CUDA wheel instructions and verify `torch.cuda.is_available()` and GPU device name before installing the rest of the ML stack.
- Pin verified dependencies in `requirements.txt`.
- Run locally via Streamlit with zero external API keys required for inference.
