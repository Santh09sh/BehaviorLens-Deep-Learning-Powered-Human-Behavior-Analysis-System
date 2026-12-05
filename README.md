# Real-Time Computer Vision System for Human Behavior Understanding

A local-first Python computer-vision application for analyzing uploaded images and videos: multi-person 2D pose estimation, temporary within-clip tracking, interpretable geometric posture rules, compact skeleton-sequence activity classification, conservative fall-like event flagging, and interactive dashboard + JSON/CSV/PDF exports.

> **Responsible-Use Boundary:** Processes **uploaded images and videos only** (no live webcam/surveillance). Performs **no** face recognition, cross-video re-identification, emotion/intent inference, or medical/emergency diagnosis. Raw uploads are deleted immediately after processing by default.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>(Home, Image, Video, Results, Settings)"] --> SVC["AnalysisService &<br/>JobManager"]
    SVC --> VAL["Media Validation &<br/>Streaming VideoReader"]
    VAL --> POSE["PoseEstimator<br/>(YOLO26n-pose / MediaPipe)"]
    POSE --> TRK["TrackerAdapter<br/>(ByteTrack / IoU Fallback)"]
    TRK --> NORM["Canonical Schema &<br/>GeometryExtractor"]
    NORM --> RULES["PostureRules &<br/>FallLikeDetector"]
    NORM --> STGCN["TemporalBuffer &<br/>CompactSTGCN"]
    RULES --> AGG["EventAggregator"]
    STGCN --> AGG
    AGG --> OUT["OverlayRenderer, Charts,<br/>VideoWriter (H.264), JSON/CSV/PDF"]
    OUT --> DB["LocalJobStore (SQLite)<br/>& Artifact Cleanup"]
```

For full requirements and architectural contracts, see [docs/PRD.md](docs/PRD.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Key Capabilities

- **Pose Estimation (`src/pose/`):** Modular `PoseEstimator` interface with Ultralytics `yolo26n-pose.pt` (17 COCO keypoints, CUDA + CPU fallback) as primary backend and optional `MediaPipe Pose Landmarker` (`mediapipe33->coco17` explicit schema adapter).
- **Streaming Video I/O (`src/media/`):** Incremental `VideoReader` and atomic `VideoWriter` (`ffmpeg_libx264` via `imageio-ffmpeg` for browser-playable H.264 MP4, with `opencv_mp4v` fallback), handling variable/missing FPS safely without loading entire clips into RAM.
- **Within-Video Tracking & Geometry (`src/tracking/`, `src/features/`):** Temporary per-clip ByteTrack IDs (reset between videos) with IoU fallback, joint-angle math, normalized hip-to-ankle spans, and keypoint quality masks.
- **Interpretable Posture Rules (`src/analysis/posture_rules.py`):** View-aware rules for `standing`, `sitting`, `bending`, and `unknown` (refusing to guess when lower bodies are occluded or landmark quality is low).
- **Temporal Activity Recognition (`src/analysis/action_classifier.py`, `training/`):** Compact masked ST-GCN (`CompactSTGCN`) trained on a video-disjoint 4-class HMDB51-Split1 subset (`{walking, running, jumping, waving}`) plus `unknown` gating.
- **Conservative Fall-Like Flag (`src/analysis/fall_like_detector.py`):** Multi-cue temporal state machine (torso tilt, normalized hip-centre drop, bounding-box aspect change, persistence, quality gate, cooldown) always labeled `possible fall-like event — review clip`.
- **Dashboard & Exports (`pages/`, `src/reporting/`, `src/storage/`):** 5-page Streamlit dashboard (`Home`, `Analyze Image`, `Analyze Video`, `Results`, `Settings`), SQLite `LocalJobStore`, track-filtered Altair timelines & joint-angle charts, and JSON / CSV / PDF (`fpdf2`) exports.

---

## Setup & Running Locally

### Target Machine & Virtual Environment
- **OS / CPU / GPU:** Windows 11 x64 | Intel Core i7-14700HX | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) | 16 GB RAM
- **Python:** 3.11.3 (64-bit)

Because this workspace sits inside OneDrive, the virtual environment is placed outside OneDrive at `C:\venvs\human-behavior-analysis`:

```powershell
& "C:\Users\Vishnu Reddy\AppData\Local\Programs\Python\Python311\python.exe" -m venv C:\venvs\human-behavior-analysis
C:\venvs\human-behavior-analysis\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verify Environment, Run Tests & Launch UI

```powershell
# 1. Check Python, PyTorch CUDA, GPU VRAM, OpenCV, FFmpeg, and disk space
python scripts/diagnose_environment.py

# 2. Run the full automated unit & integration test suite
pytest -v

# 3. Launch the Streamlit web application
streamlit run app.py

# 4. Or run a quick CLI demo (defaults to Ultralytics sample bus.jpg)
python scripts/run_demo.py
```

---

## Measured Benchmarks & Evaluation

All numbers below were measured locally on the target Windows 11 laptop (`Intel Core i7-14700HX`, `NVIDIA GeForce RTX 4060 Laptop GPU`, `PyTorch 2.15.0+cu134`, `Ultralytics 8.4.227`).

### 1. Runtime Throughput (`scripts/benchmark_pipeline.py`)

| Workload | Model / Preset | Resolution | Device | Measured Result | Peak GPU VRAM |
| --- | --- | --- | --- | --- | --- |
| Image pose (10 runs, 2 warmup) | `yolo26n-pose.pt` (`640px`) | `810x1080` (`bus.jpg`, 4 people) | `cuda:0` | **11.30 ms** mean (`p95: 11.95 ms`) | `54.36 MB` |
| Image pose (5 runs, 2 warmup) | `yolo26n-pose.pt` (`640px`) | `810x1080` (`bus.jpg`, 4 people) | `cpu` | **39.93 ms** mean (`p95: 41.34 ms`) | `N/A` |
| Video end-to-end (`Balanced`) | `sample=1`, `640px`, ByteTrack + Geometry + ST-GCN + Fall + H.264 | `640x480` (30 frames) | `cuda:0` | **35.22 effective FPS** (`0.852 s`, `96.7%` usable pose frames) | `66.16 MB` |
| Video end-to-end (`Fast`) | `sample=2`, `480px`, ByteTrack + Geometry + ST-GCN + Fall + H.264 | `640x480` (30 frames) | `cuda:0` | **55.47 effective FPS** (`0.541 s`, `93.3%` usable pose frames) | `72.45 MB` |

Re-run locally with:
```powershell
python scripts/benchmark_pipeline.py --output-json artifacts/benchmark_report.json
```

### 2. Temporal Action Model (`CompactSTGCN` on HMDB51-Split1 4-Class Subset)

- **Dataset & Split:** OpenMMLab MMAction2 `hmdb51_2d.pkl` (2D COCO-17 skeletons), official video-disjoint `split1` (`train1` split video-disjointly into `train` and `59`-clip `val`; evaluated clip-level on `118` held-out `test1` clips after filtering `<8` valid-frame clips).
- **Reproduce Training & Evaluation:**
  ```powershell
  python -m training.train_stgcn --epochs 60 --batch-size 32 --seed 42
  python -m training.evaluate --checkpoint models/stgcn_actions.pt --dataset-npz data/processed/hmdb51_4class_split1.npz --split test
  ```
- **Held-Out Test (`test1`, `n=118`, `cuda:0`):**
  - **Accuracy:** `64.41%` (4-class chance: `25.00%`)
  - **Macro Precision / Recall / F1:** `0.6733` / `0.6463` / `0.6335`
  - **Per-class F1:** `walking`: `0.6154` (n=30) | `running`: `0.7042` (n=29) | `jumping`: `0.7143` (n=29) | `waving`: `0.5000` (n=30)
  - **Confusion Matrix** (`[walking, running, jumping, waving]` rows=true, cols=pred):
    `[[20, 6, 2, 2], [1, 25, 2, 1], [0, 9, 20, 0], [14, 2, 3, 11]]`

### 3. Fall-Like Heuristic Verification (`FallLikeDetector`)
- Evaluated on `6` controlled synthetic trajectory scenarios (`synthetic_fall_transition`, `continuous_standing`, `normal_sitting`, `standing_bend_without_hip_drop`, `single_frame_spike_recovery`, `low_confidence_occluded_horizontal`): **TP=1, FP=0, FN=0, TN=5** (`event_precision=1.0`, `event_recall=1.0`). Not evaluated on an external clinical fall video benchmark.

---

## Repository Structure

```text
app.py                      # Streamlit Home & recent sessions
pages/
  1_Analyze_Image.py        # Single-image pose, joint angles & exports
  2_Analyze_Video.py        # Streaming video inference, tracking, ST-GCN & fall flags
  3_Results.py              # SQLite session browser, timelines, angle plots & PDF export
  4_Settings.py             # Config, diagnostics, storage cleanup & license notices
src/
  config/settings.py        # Environment & threshold configuration
  application/              # AnalysisService & JobManager presets/cancellation
  media/                    # Media validation, ImageReader, VideoReader/VideoWriter
  pose/                     # PoseEstimator interface, canonical schemas, YOLO & MediaPipe
  tracking/tracker.py       # ByteTrack adapter & IoU fallback
  features/                 # Joint-angle geometry & TemporalBuffer
  analysis/                 # PostureRules, CompactSTGCN, FallLikeDetector, EventAggregator
  visualization/            # Skeleton overlays & matplotlib/Altair charts
  reporting/                # JSON, CSV & fpdf2 PDF report builders
  storage/job_store.py      # SQLite metadata store & cleanup
training/                   # HMDB51 video-disjoint dataset loader, train & eval CLIs
scripts/                    # diagnose_environment.py, run_demo.py, benchmark_pipeline.py
tests/                      # Unit & integration test suite
docs/                       # PRD.md and ARCHITECTURE.md
models/                     # Gitignored weights (yolo26n-pose.pt, stgcn_actions.pt, pose_landmarker_lite.task)
data/                       # Gitignored raw/processed datasets; sample readme
artifacts/                  # Gitignored job outputs, benchmark JSON, and jobs.db
```

---

## Citations & Research Basis

- **OpenPose:** Cao et al., *Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*, CVPR 2017 / TPAMI 2019 (`arXiv:1611.08050`, `arXiv:1812.08008`)
- **BlazePose / MediaPipe:** Bazarevsky et al., *On-device Real-time Body Pose tracking*, 2020 (`arXiv:2006.10204`); Google MediaPipe Pose Landmarker
- **ST-GCN:** Yan, Xiong, and Lin, *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018 (`arXiv:1801.07455`)
- **PoseC3D:** Duan et al., *Revisiting Skeleton-based Action Recognition*, 2021 (`arXiv:2104.13586`)
- **BlazePose + ST-GCN:** Alsawadi and Rio, *Human Action Recognition using BlazePose Skeleton on Spatial Temporal Graph Convolutional Neural Networks*, 2022
- **Ultralytics YOLO Pose & Tracking:** `https://docs.ultralytics.com/tasks/pose`, `https://docs.ultralytics.com/modes/track`
- **HMDB51 & MMAction2 Skeletons:** Kuehne et al., *HMDB: A Large Video Database for Human Motion Recognition*, ICCV 2011; OpenMMLab MMAction2 2D skeletons (`hmdb51_2d.pkl`)

---

## Licensing & Known Limitations

### License Summary
| Component | License | Note |
| --- | --- | --- |
| Ultralytics (`ultralytics`, `yolo26n-pose.pt`) | **AGPL-3.0** (or Enterprise) | Project is **not** unrestricted proprietary software; AGPL-3.0 obligations apply if redistributed. |
| MediaPipe (`mediapipe`, `pose_landmarker_lite.task`) | **Apache-2.0** | Optional secondary CPU backend. |
| PyTorch / OpenCV / Streamlit / imageio-ffmpeg / fpdf2 | BSD-3 / Apache-2.0 / LGPL-3.0 | Bundled per pinned `requirements.txt`. |
| HMDB51 Skeleton Data | Academic / Non-commercial terms | Kept gitignored under `data/raw/`. |

### Known Limitations
1. **2D Viewpoint & Occlusion Sensitivity:** Single-camera 2D angles foreshorten in frontal views; waist-up views intentionally emit `unknown` rather than guessing `standing` vs `sitting`.
2. **Track Activation & ID Switches:** ByteTrack requires 1 confirmation frame when people enter after blank frames and can switch IDs during heavy occlusion or rapid crossing.
3. **Bounded Action Vocabulary:** `CompactSTGCN` predicts only `{walking, running, jumping, waving}` plus `unknown`; upper-body-only `waving` clips show confusion with `walking` (`14/30` test clips).
4. **Uncalibrated Scores:** Reported confidence values are uncalibrated model/heuristic scores.
5. **Fall-Like Heuristic Scope:** Evaluated on controlled synthetic trajectories; rapid falls that break tracker continuity can miss a flag, and real-world non-fall floor activities (e.g., lying down quickly) can trigger false review alerts.
