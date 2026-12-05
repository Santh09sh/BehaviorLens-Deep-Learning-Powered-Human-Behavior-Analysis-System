# Product Requirements Document

**Version:** 1.0 | **Project:** Real-Time Computer Vision System for Human Behavior Understanding
**Prepared:** 5 December 2026 | **Target:** Moderate, portfolio-ready implementation

---

## 1. Executive Summary

Build a desktop-local web application that accepts image and video files, estimates human body pose, tracks people through video frames, derives interpretable posture/movement features, classifies a bounded set of activities, flags possible fall-like events, and produces visual and downloadable analysis reports. The system is intended as a moderate-level academic/portfolio project, not a production surveillance or medical product.

## 2. Problem Statement

Raw video contains movement information but is difficult to inspect consistently. The application converts visual input into structured pose landmarks, movement measurements, and time-based activity summaries. It makes analysis inspectable by showing the skeleton and the evidence behind each label rather than presenting an unexplained AI verdict.

## 3. Goals and Measurable Outcomes

- Support JPG, JPEG, PNG and MP4, AVI, MOV inputs where the installed OpenCV/FFmpeg build can decode them.
- On images: detect people, estimate 2D body keypoints, draw skeletons, compute available joint angles, and provide a posture snapshot.
- On videos: process frames, maintain person IDs where tracking is available, generate annotated output video, and build an activity timeline.
- Provide interpretable baseline labels: `standing`, `sitting`, `bending`, `walking`, `running`, `jumping`, `waving/arm-raising`, and `possible fall-like event`. `unknown` / uncertain is a valid output.
- Show confidence/quality indicators and distinguish model predictions from geometric heuristics.
- Run inference locally on the RTX 4060 GPU when compatible; provide CPU fallback.
- Export annotated video/image, keypoint/metrics JSON or CSV, and a concise PDF report.

## 4. Non-Goals and Safety Boundaries

- No live webcam or real-time camera stream in release 1.0; uploaded image/video only.
- No identity recognition, face recognition, emotion inference, demographic inference, intent inference, lie detection, or personality analysis.
- No medical diagnosis, injury diagnosis, fitness prescription, or definitive emergency detection. A fall-like label is only an alert for human review.
- No covert surveillance, person re-identification across separate videos, cloud upload requirement, or multi-camera 3D reconstruction.
- No claim that every human behavior can be detected. Labels are limited to the classes trained/tested.

## 5. Target Users and Primary User Stories

| User | User Story | Acceptance Outcome |
| --- | --- | --- |
| Student / researcher | As a user, I upload a photo and inspect detected body landmarks. | Annotated image, keypoints, and valid joint-angle measurements are displayed. |
| Portfolio reviewer | As a reviewer, I upload a clip and see what the system recognized over time. | Annotated video and timestamped activity segments can be viewed/exported. |
| Developer | As a developer, I can switch model backend/configuration without rewriting the UI. | Inference is behind a stable `PoseEstimator` interface and config file. |

## 6. Functional Requirements

| ID / Feature | Requirement |
| --- | --- |
| **FR-01 Upload & validation** | Accept supported image/video formats; enforce configurable file-size and duration limits; validate actual decode, not extension only; show actionable errors. |
| **FR-02 Image inference** | Run pose inference on an uploaded image; draw person boxes, keypoints, and skeleton connections; show per-person keypoint visibility/confidence. |
| **FR-03 Video inference** | Read video metadata; process frames; preserve original FPS/resolution metadata; allow configurable frame sampling and resize. |
| **FR-04 Person tracking** | Assign temporary track IDs within one video; do not claim identity. Use tracker only when model/backend supports it. |
| **FR-05 Posture analysis** | Calculate normalized joint angles and geometric posture cues; return label plus rule evidence and confidence/quality status. |
| **FR-06 Activity recognition** | Classify temporal keypoint sequences for a small, documented activity vocabulary; include unknown/low-confidence state. |
| **FR-07 Fall-like event flag** | Use temporal body orientation, hip-height change, and motion cues with persistence/debounce; label as possible fall-like event, not confirmed fall. |
| **FR-08 Timeline & analytics** | Display timestamped labels, durations, per-track counts, event markers, and summary charts. |
| **FR-09 Export** | Save annotated image/video, JSON keypoints/events, CSV summary, and PDF report. |
| **FR-10 Performance telemetry** | Display processing FPS, elapsed time, inference device, and sampled-frame count. |
| **FR-11 Privacy** | Process locally by default; delete temporary raw uploads and intermediate files after processing or user deletion. |
| **FR-12 Error handling** | Handle corrupt/unsupported media, no-person frames, low-confidence poses, GPU unavailable, and interrupted processing. |

## 7. Proposed Activity Taxonomy

| Class | Initial Implementation | Notes |
| --- | --- | --- |
| Standing | Geometry/rules initially | Stable torso orientation and hip/knee configuration. |
| Sitting | Geometry/rules initially | Approximate hip/knee angles; camera view matters. |
| Bending | Geometry/rules initially | Torso-to-hip/vertical angle; avoid overclaiming. |
| Walking | Temporal model / baseline rules | Requires several consecutive frames. |
| Running | Temporal model | May be confused with walking at low frame rate. |
| Jumping | Temporal model | Requires temporal rise/fall pattern. |
| Arm raise / waving | Temporal model or keypoint motion rules | Waving vs holding arm up needs temporal evidence. |
| Possible fall-like event | Temporal rules + optional learned classifier | Alert only; evaluate separately. |
| Unknown | Confidence/quality gate | Use when pose is incomplete or class confidence is low. |

## 8. User Experience / Screens

1. **Home**: Project overview, supported formats, privacy note, recent local sessions.
2. **Analyze (Image / Video)**: Upload image/video, choose analysis preset (Fast / Balanced), optional frame sampling and confidence thresholds.
3. **Results & Timeline**: Side-by-side / overlay-toggle media view derived from processed outputs, playback controls, person selector, joint-angle panel, activity segments, possible fall-like event markers, and 1-click Delete Job button.
4. **Export**: Annotated media, JSON/CSV, and PDF report downloads.
5. **Settings / About**: Model name/version, device, thresholds, storage cleanup, license, and limitations.

## 9. Non-Functional Requirements

| Area | Target / Requirement |
| --- | --- |
| **Performance** | Use RTX 4060 8 GB where supported; start with nano pose model, 640px input, and optional frame sampling. Measure on actual clips; do not promise a fixed FPS before benchmarking. |
| **Memory** | Avoid loading full videos into RAM; stream frames and write output incrementally. Keep model loaded between jobs. |
| **Reliability** | Long video processing must be cancellable and report progress; write outputs atomically where practical. |
| **Usability** | Clear progress, validation messages, model/device status, and visible uncertainty. |
| **Maintainability** | Separate UI, media I/O, inference, geometry, temporal classification, and reporting. |
| **Reproducibility** | Record model name/version, config, thresholds, input metadata, and application version in each report. |
| **Security** | Validate uploads, generate server-side filenames, restrict file size/duration, avoid arbitrary path access, clean temporary files. |

## 10. Acceptance Criteria for v1

- Image path works end-to-end and outputs an annotated image plus machine-readable keypoints.
- Video path works end-to-end and outputs playable annotated video plus timestamped events.
- Person track IDs remain stable in simple, unobstructed clips; ID switches are documented as a limitation.
- Posture rules are unit-tested on synthetic keypoint arrays and visibly expose their rule basis.
- Temporal classifier has a reproducible training/evaluation script and reports per-class precision, recall, F1, and confusion matrix.
- Fall-like event logic is evaluated separately and never presented as a medical or guaranteed safety detector.
- Application runs on the supplied Windows laptop with GPU inference where the installed PyTorch/CUDA stack supports it, and CPU fallback works.
- README contains setup, architecture, demo instructions, model/dataset citations, licenses, limitations, and benchmark methodology.

## 11. Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Pose occlusion / side views | Expose keypoint visibility; skip or mark uncertain frames; test varied viewpoints. |
| Fast actions missed by frame sampling | Make sampling configurable; recommend full-frame mode for short fast-motion clips. |
| False fall alerts | Require multiple temporal cues, persistence, and cooldown; call it possible fall-like event. |
| GPU dependency mismatch | Pin tested versions; add startup diagnostic and CPU fallback; do not install CUDA toolkit blindly. |
| Dataset domain mismatch | Use subject/video-disjoint splits and test user-recorded clips; disclose generalization limits. |
| Licensing | Audit each code/model/dataset license before distribution or commercial use; Ultralytics uses AGPL-3.0 or Enterprise licensing. |

## 12. Delivery Plan

| Milestone | Deliverable | Exit Gate |
| --- | --- | --- |
| M0 | Environment and GPU diagnostic | PyTorch reports CUDA availability or CPU fallback is documented. |
| M1 | Image pose MVP | Annotated image + keypoint JSON. |
| M2 | Video processing | Annotated video, progress, and metadata. |
| M3 | Tracking and geometry | Track IDs, joint angles, and posture rules. |
| M4 | Temporal activity model | Training pipeline and evaluation metrics. |
| M5 | Fall-like event logic | Temporal alert with explicit caveats and test cases. |
| M6 | Dashboard and exports | Usable results UI, PDF/CSV/JSON exports. |
| M7 | Portfolio polish | README, architecture diagram, sample media, benchmark, and demo script. |

## 13. Success Metrics

Report measured image inference latency, video processing FPS, peak GPU memory, percentage of frames with usable poses, per-class precision/recall/F1, confusion matrix, event-level fall-like precision/recall, and tracking ID switches on selected test clips. Publish hardware, resolution, frame-sampling rate, model version, and test-set split with every benchmark.

## 14. Research and Implementation Basis

- OpenPose: Cao et al., *Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*, CVPR 2017 / TPAMI 2019 (`https://arxiv.org/abs/1611.08050`, `https://arxiv.org/abs/1812.08008`)
- OpenPose repository: `https://github.com/CMU-Perceptual-Computing-Lab/openpose`
- BlazePose: Bazarevsky et al., *On-device Real-time Body Pose tracking*, 2020 (`https://arxiv.org/abs/2006.10204`)
- MediaPipe Pose Landmarker: `https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker`
- ST-GCN: Yan, Xiong, and Lin, *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018 (`https://arxiv.org/abs/1801.07455`)
- PoseC3D: Duan et al., *Revisiting Skeleton-based Action Recognition*, 2021 (`https://arxiv.org/abs/2104.13586`)
- Alsawadi and Rio, *Human Action Recognition using BlazePose Skeleton on Spatial Temporal Graph Convolutional Neural Networks*, 2022 (`https://discovery.ucl.ac.uk/id/eprint/10164615/`)
- Ultralytics pose & tracking docs: `https://docs.ultralytics.com/tasks/pose`, `https://docs.ultralytics.com/modes/track`
- UCF101 dataset: Soomro, Zamir, and Shah, 2012 (`https://www.crcv.ucf.edu/research/data-sets/ucf101/`)

## 15. Clarifications Recorded at Setup

- **Privacy vs. Results comparison**: Raw uploaded files are deleted immediately after job processing completes; side-by-side / overlay-toggle previews are served from processed job outputs alongside a 1-click Delete Job button.
- **M4 dataset alignment**: Because UCF101 focuses primarily on sports/exercise classes rather than plain `walking`, `running`, or `waving`, M4 targets HMDB51 (which includes `walk`, `run`, `jump`, `wave`, `sit`, `stand`, `fall_floor`) or a documented pose-mapped subset if dataset download/access permits; otherwise the pipeline is verified with synthetic tests and the pretrained checkpoint remains explicitly pending.
