"""Reproducible local benchmark suite measuring latency, effective FPS, GPU memory, and fall-heuristic scenarios."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from src.analysis.action_classifier import ActionClassifier
from src.analysis.fall_like_detector import FallLikeDetector
from src.analysis.posture_rules import assess_person_posture
from src.application.analysis_service import AnalysisService
from src.config import AppSettings, get_settings
from src.media.video_io import VideoWriter
from src.pose.schema import (
    COCO_KEYPOINT_NAMES,
    PersonPose,
    coco17_to_canonical_keypoints,
    compute_pose_quality,
)
from src.pose.yolo_pose import DEFAULT_YOLO_POSE_MODEL, YoloPoseEstimator


def _make_pose(
    *,
    frame_index: int,
    timestamp_ms: float,
    shoulder_xy: tuple[float, float],
    hip_xy: tuple[float, float],
    knee_xy: tuple[float, float],
    ankle_xy: tuple[float, float],
    bbox: list[float],
    kp_conf: float = 0.9,
) -> PersonPose:
    sx, sy = shoulder_xy
    hx, hy = hip_xy
    kx, ky = knee_xy
    ax, ay = ankle_xy
    joints = {
        "nose": (sx, sy - 30.0, kp_conf),
        "left_eye": (sx - 4.0, sy - 34.0, kp_conf),
        "right_eye": (sx + 4.0, sy - 34.0, kp_conf),
        "left_ear": (sx - 8.0, sy - 30.0, kp_conf),
        "right_ear": (sx + 8.0, sy - 30.0, kp_conf),
        "left_shoulder": (sx - 12.0, sy, kp_conf),
        "right_shoulder": (sx + 12.0, sy, kp_conf),
        "left_elbow": (sx - 18.0, sy + 20.0, kp_conf),
        "right_elbow": (sx + 18.0, sy + 20.0, kp_conf),
        "left_wrist": (sx - 20.0, sy + 38.0, kp_conf),
        "right_wrist": (sx + 20.0, sy + 38.0, kp_conf),
        "left_hip": (hx - 10.0, hy, kp_conf),
        "right_hip": (hx + 10.0, hy, kp_conf),
        "left_knee": (kx - 10.0, ky, kp_conf),
        "right_knee": (kx + 10.0, ky, kp_conf),
        "left_ankle": (ax - 10.0, ay, kp_conf),
        "right_ankle": (ax + 10.0, ay, kp_conf),
    }
    raw = [list(joints[name]) for name in COCO_KEYPOINT_NAMES]
    kps = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=0.3)
    quality = compute_pose_quality(kps, min_keypoint_confidence=0.3)
    return PersonPose(
        track_id=1,
        bbox_xyxy=bbox,
        detection_confidence=0.92,
        keypoints=kps,
        backend_name="synthetic",
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        pose_quality=quality,
    )


def _upright_pose(idx: int, ts_ms: float, *, kp_conf: float = 0.9) -> PersonPose:
    return _make_pose(
        frame_index=idx,
        timestamp_ms=ts_ms,
        shoulder_xy=(200.0, 100.0),
        hip_xy=(200.0, 200.0),
        knee_xy=(200.0, 280.0),
        ankle_xy=(200.0, 360.0),
        bbox=[170.0, 60.0, 230.0, 370.0],
        kp_conf=kp_conf,
    )


def _horizontal_low_pose(idx: int, ts_ms: float, *, kp_conf: float = 0.9) -> PersonPose:
    return _make_pose(
        frame_index=idx,
        timestamp_ms=ts_ms,
        shoulder_xy=(130.0, 320.0),
        hip_xy=(225.0, 335.0),
        knee_xy=(295.0, 340.0),
        ankle_xy=(360.0, 345.0),
        bbox=[100.0, 285.0, 380.0, 375.0],
        kp_conf=kp_conf,
    )


def evaluate_fall_heuristic_scenarios() -> dict[str, Any]:
    """Evaluate FallLikeDetector precision/recall across controlled synthetic scenarios."""
    detector = FallLikeDetector()

    scenarios: list[tuple[str, bool, list[Any]]] = [
        (
            "synthetic_fall_transition",
            True,
            [_upright_pose(i, i * 100.0) for i in range(4)]
            + [_horizontal_low_pose(i, i * 100.0) for i in range(4, 12)],
        ),
        (
            "continuous_standing",
            False,
            [_upright_pose(i, i * 100.0) for i in range(15)],
        ),
        (
            "normal_sitting",
            False,
            [_upright_pose(i, i * 100.0) for i in range(4)]
            + [
                _make_pose(
                    frame_index=i,
                    timestamp_ms=i * 100.0,
                    shoulder_xy=(200.0, 180.0),
                    hip_xy=(200.0, 270.0),
                    knee_xy=(260.0, 270.0),
                    ankle_xy=(260.0, 355.0),
                    bbox=[170.0, 140.0, 280.0, 365.0],
                )
                for i in range(4, 12)
            ],
        ),
        (
            "standing_bend_without_hip_drop",
            False,
            [_upright_pose(i, i * 100.0) for i in range(4)]
            + [
                _make_pose(
                    frame_index=i,
                    timestamp_ms=i * 100.0,
                    shoulder_xy=(265.0, 130.0),
                    hip_xy=(200.0, 200.0),
                    knee_xy=(200.0, 280.0),
                    ankle_xy=(200.0, 360.0),
                    bbox=[175.0, 95.0, 290.0, 370.0],
                )
                for i in range(4, 12)
            ],
        ),
        (
            "single_frame_spike_recovery",
            False,
            [_upright_pose(i, i * 100.0) for i in range(4)]
            + [_horizontal_low_pose(4, 400.0)]
            + [_upright_pose(i, i * 100.0) for i in range(5, 12)],
        ),
        (
            "low_confidence_occluded_horizontal",
            False,
            [_upright_pose(i, i * 100.0) for i in range(4)]
            + [_horizontal_low_pose(i, i * 100.0, kp_conf=0.05) for i in range(4, 12)],
        ),
    ]

    tp = fp = fn = tn = 0
    details: list[dict[str, Any]] = []
    for name, expected_alert, seq in scenarios:
        detector.reset()
        fired = False
        for p in seq:
            geom, _ = assess_person_posture(p, frame_height=480)
            if detector.update(p, geom) is not None:
                fired = True
        if expected_alert and fired:
            tp += 1
        elif not expected_alert and fired:
            fp += 1
        elif expected_alert and not fired:
            fn += 1
        else:
            tn += 1
        details.append({"scenario": name, "expected": expected_alert, "fired": fired})

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "scenario_count": len(scenarios),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "details": details,
    }


def benchmark_image_pose(
    *,
    models_dir: Path,
    device: str,
    runs: int = 10,
) -> dict[str, Any]:
    from ultralytics.utils import ASSETS

    img_path = Path(ASSETS) / "bus.jpg"
    img_bgr = cv2.imread(str(img_path))
    assert img_bgr is not None

    est = YoloPoseEstimator(model_name=DEFAULT_YOLO_POSE_MODEL, models_dir=models_dir)
    est.load(device)
    meta = est.metadata()

    if meta["device"].startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    for _ in range(2):
        est.infer_image(img_bgr, imgsz=640)

    latencies_ms: list[float] = []
    persons_detected = 0
    for _ in range(runs):
        t0 = time.perf_counter()
        persons = est.infer_image(img_bgr, imgsz=640)
        if meta["device"].startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        persons_detected = len(persons)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if meta["device"].startswith("cuda") and torch.cuda.is_available()
        else None
    )

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "image_source": "ultralytics/assets/bus.jpg",
        "resolution": f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
        "model": meta["model_name"],
        "device": meta["device"],
        "runs": runs,
        "persons_detected": persons_detected,
        "mean_latency_ms": round(float(arr.mean()), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "peak_gpu_memory_mb": peak_vram_mb,
    }


def benchmark_video_pipeline(
    *,
    models_dir: Path,
    action_ckpt: Path,
    preset_name: str,
    frame_sample: int,
    imgsz: int,
    num_frames: int = 30,
) -> dict[str, Any]:
    from ultralytics.utils import ASSETS

    bus = cv2.resize(cv2.imread(str(Path(ASSETS) / "bus.jpg")), (640, 480))
    zid = cv2.resize(cv2.imread(str(Path(ASSETS) / "zidane.jpg")), (640, 480))

    est = YoloPoseEstimator(model_name=DEFAULT_YOLO_POSE_MODEL, models_dir=models_dir)
    est.load("auto")
    act = None
    if action_ckpt.is_file():
        act = ActionClassifier(checkpoint_path=action_ckpt, device="auto")
        act.load()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clip_path = tmp_dir / "bench_clip.mp4"
        with VideoWriter(clip_path, width=640, height=480, fps=15.0, prefer_h264=False) as w:
            for idx in range(num_frames):
                w.write(bus if idx < (num_frames // 2) else zid)

        settings = AppSettings(
            project_root=tmp_dir,
            artifacts_dir=tmp_dir / "artifacts",
            models_dir=models_dir,
            data_dir=tmp_dir / "data",
            action_checkpoint_path=action_ckpt,
        )
        service = AnalysisService(settings=settings, estimator=est, action_classifier=act)

        if est.metadata()["device"].startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        res = service.analyze_video_file(
            clip_path,
            preset_name=preset_name,
            frame_sample=frame_sample,
            imgsz=imgsz,
            prefer_h264=True,
            enable_tracking=True,
            enable_action_recognition=True,
            enable_fall_detection=True,
        )
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if est.metadata()["device"].startswith("cuda") and torch.cuda.is_available()
            else None
        )

        frames = res.json_payload["frames"]
        inferred = [f for f in frames if f.get("inferred")]
        usable_frames = sum(
            1
            for f in inferred
            if any(p["pose_quality"]["is_usable"] for p in f.get("persons", []))
        )
        usable_pct = (
            round(100.0 * usable_frames / len(inferred), 1) if inferred else 0.0
        )

        return {
            "preset": preset_name,
            "resolution": "640x480",
            "frame_sample": frame_sample,
            "imgsz": imgsz,
            "telemetry": res.telemetry,
            "usable_pose_frames_pct": usable_pct,
            "peak_gpu_memory_mb": peak_vram_mb,
        }


def run_all_benchmarks(settings: AppSettings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    report: dict[str, Any] = {
        "image_cuda": (
            benchmark_image_pose(models_dir=cfg.models_dir, device="cuda:0", runs=10)
            if torch.cuda.is_available()
            else None
        ),
        "image_cpu": benchmark_image_pose(
            models_dir=cfg.models_dir, device="cpu", runs=5
        ),
        "video_balanced": benchmark_video_pipeline(
            models_dir=cfg.models_dir,
            action_ckpt=cfg.action_checkpoint_path,
            preset_name="Balanced",
            frame_sample=1,
            imgsz=640,
            num_frames=30,
        ),
        "video_fast": benchmark_video_pipeline(
            models_dir=cfg.models_dir,
            action_ckpt=cfg.action_checkpoint_path,
            preset_name="Fast",
            frame_sample=2,
            imgsz=480,
            num_frames=30,
        ),
        "fall_heuristic_scenarios": evaluate_fall_heuristic_scenarios(),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible local pipeline benchmarks.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/benchmark_report.json"),
    )
    args = parser.parse_args(argv)

    report = run_all_benchmarks()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
