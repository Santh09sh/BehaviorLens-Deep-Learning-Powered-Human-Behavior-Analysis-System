"""Unit and integration tests for M4 temporal buffer, CompactSTGCN, and HMDB51 pipeline."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.action_classifier import (
    ActionClassifier,
    CompactSTGCN,
    build_coco17_spatial_graph,
)
from src.application.analysis_service import AnalysisService
from src.config import AppSettings
from src.features.geometry import GeometryExtractor
from src.features.temporal import TemporalBuffer, normalize_raw_coco17_sequence
from src.pose.schema import PersonPose, coco17_to_canonical_keypoints, compute_pose_quality
from tests.test_pose_image_mvp import _StubPoseEstimator, _make_coco_person
from tests.test_video_pipeline import _blank_frames, _make_synthetic_video
from training.datasets import extract_source_video_group, prepare_hmdb51_subset
from training.evaluate import compute_classification_metrics, evaluate_checkpoint
from training.train_stgcn import train_stgcn_from_npz


def test_normalize_raw_coco17_sequence_padding_velocity_and_mask() -> None:
    # 5-frame sequence -> padded to target_length=10 at the tail
    xy = np.zeros((5, 17, 2), dtype=np.float32)
    sc = np.zeros((5, 17), dtype=np.float32)
    base = np.array([[p[0], p[1]] for p in _make_coco_person()], dtype=np.float32)
    base_sc = np.array([p[2] for p in _make_coco_person()], dtype=np.float32)
    for t in range(5):
        xy[t] = base + np.array([t * 2.0, 0.0], dtype=np.float32)
        sc[t] = base_sc
        # Zero out left_ankle on frame 2 to verify joint masking
        if t == 2:
            sc[t, 15] = 0.05

    seq, mask, valid_frames = normalize_raw_coco17_sequence(
        xy, sc, min_keypoint_confidence=0.3, target_length=10
    )
    assert seq.shape == (5, 10, 17)
    assert mask.shape == (10, 17)
    assert valid_frames == 5
    # First 5 frames are zero-padded
    assert float(mask[:5].sum()) == 0.0
    # Frame index 5+2=7 has left_ankle masked out
    assert mask[7, 15] == 0.0
    assert float(seq[:, 7, 15].sum()) == 0.0


def test_temporal_buffer_update_sequence_and_prune() -> None:
    buf = TemporalBuffer(window_size=12)
    for f_idx in range(4):
        raw = _make_coco_person(offset_x=f_idx * 3.0)
        kps = coco17_to_canonical_keypoints(raw, min_keypoint_confidence=0.3)
        q = compute_pose_quality(kps, min_keypoint_confidence=0.3)
        person = PersonPose(
            track_id=7,
            bbox_xyxy=[150.0, 45.0, 250.0, 310.0],
            detection_confidence=0.9,
            keypoints=kps,
            backend_name="stub",
            frame_index=f_idx,
            timestamp_ms=f_idx * 100.0,
            pose_quality=q,
        )
        geom = GeometryExtractor.extract_static(person)
        buf.update(person, geom)

    seq, mask, valid_frames = buf.build_sequence(7)  # type: ignore[misc]
    assert seq.shape == (5, 12, 17)
    assert mask.shape == (12, 17)
    assert valid_frames == 4

    buf.prune_stale(current_timestamp_ms=10000.0, max_age_ms=2000.0)
    assert buf.build_sequence(7) is None


def test_compact_stgcn_forward_and_unloaded_classifier() -> None:
    adj = build_coco17_spatial_graph()
    assert adj.shape == (3, 17, 17)

    model = CompactSTGCN(num_classes=4)
    x = torch.randn(2, 5, 30, 17)
    mask = torch.ones(2, 30, 17)
    mask[:, :5, :] = 0.0
    logits = model(x, mask)
    assert logits.shape == (2, 4)

    clf = ActionClassifier(checkpoint_path=Path("nonexistent_model.pt"))
    assert clf.load() is False
    pred = clf.predict(np.zeros((5, 30, 17), dtype=np.float32), np.ones((30, 17), dtype=np.float32))
    assert pred.label == "unknown"
    assert pred.is_model_backed is False


def test_classification_metrics_exact() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    m = compute_classification_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_synthetic_hmdb51_disjoint_prepare_train_and_eval(tmp_path: Path) -> None:
    # Build tiny synthetic MMAction2-format pkl with multiple clips per movie group
    base_person = np.array([[p[0], p[1]] for p in _make_coco_person()], dtype=np.float32)
    base_score = np.full((17,), 0.9, dtype=np.float32)

    annotations = []
    train1_ids = []
    test1_ids = []
    rng = np.random.default_rng(7)

    label_specs = [
        (49, "walk"),
        (32, "run"),
        (19, "jump"),
        (50, "wave"),
    ]
    for lbl, token in label_specs:
        for grp_idx in range(4):
            clip_id = f"Movie{grp_idx}_{token}_f_cm_np1_fr_med_0"
            t_len = 24
            seq_xy = np.broadcast_to(base_person, (1, t_len, 17, 2)).copy()
            seq_xy += rng.normal(0.0, 2.0 + lbl * 0.02, size=seq_xy.shape).astype(np.float32)
            seq_sc = np.broadcast_to(base_score, (1, t_len, 17)).copy()
            annotations.append(
                {
                    "frame_dir": clip_id,
                    "total_frames": t_len,
                    "img_shape": (240, 320),
                    "original_shape": (240, 320),
                    "label": lbl,
                    "keypoint": seq_xy,
                    "keypoint_score": seq_sc,
                }
            )
            if grp_idx < 3:
                train1_ids.append(clip_id)
            else:
                test1_ids.append(clip_id)

    pkl_path = tmp_path / "mini_hmdb51_2d.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(
            {"split": {"train1": train1_ids, "test1": test1_ids}, "annotations": annotations},
            f,
        )

    assert extract_source_video_group("Oceans12_walk_u_cm_np1_fr_med_10", "walk") == "Oceans12"

    npz_path = prepare_hmdb51_subset(
        pkl_path,
        tmp_path / "processed",
        split_id=1,
        window_size=16,
        train_stride=8,
        seed=42,
    )
    ckpt_path = tmp_path / "models" / "stgcn_mini.pt"
    summary = train_stgcn_from_npz(
        npz_path,
        ckpt_path,
        epochs=3,
        batch_size=4,
        device="cpu",
        seed=42,
    )
    assert ckpt_path.is_file()
    assert summary["test_metrics"]["total_samples"] == 4

    eval_report = evaluate_checkpoint(ckpt_path, npz_path, split_name="test", device="cpu")
    assert eval_report["class_names"] == ["walking", "running", "jumping", "waving"]
    assert len(eval_report["confusion_matrix"]) == 4

    clf = ActionClassifier(checkpoint_path=ckpt_path, confidence_threshold=0.1, min_valid_frames=8, device="cpu")
    assert clf.load() is True
    pred = clf.predict(
        np.zeros((5, 16, 17), dtype=np.float32),
        np.ones((16, 17), dtype=np.float32),
        valid_frame_count=16,
    )
    assert pred.is_model_backed is True
    assert pred.label in {"walking", "running", "jumping", "waving"}


def test_real_checkpoint_and_video_service_integration(tmp_path: Path) -> None:
    ckpt_path = Path("models/stgcn_actions.pt")
    if not ckpt_path.is_file():
        pytest.skip("Trained models/stgcn_actions.pt not present.")

    clf = ActionClassifier(
        checkpoint_path=ckpt_path,
        confidence_threshold=0.35,
        min_valid_frames=8,
        device="auto",
    )
    assert clf.load() is True
    assert clf.class_names == ["walking", "running", "jumping", "waving"]

    # Video service integration with 14 blank frames + StubPoseEstimator (1 tracked person)
    clip = _make_synthetic_video(tmp_path / "act.mp4", _blank_frames(14), fps=15.0)
    settings = AppSettings(
        project_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        models_dir=Path("models"),
        data_dir=tmp_path / "data",
        action_checkpoint_path=ckpt_path,
        action_min_valid_frames=8,
    )
    service = AnalysisService(
        settings=settings,
        estimator=_StubPoseEstimator(person_count=1),
        action_classifier=clf,
    )
    res = service.analyze_video_bytes(
        clip.read_bytes(),
        "act.mp4",
        frame_sample=1,
        enable_tracking=True,
        enable_action_recognition=True,
        prefer_h264=False,
    )
    action_events = [
        e for e in res.json_payload["events"] if e["evidence"].get("category") == "action"
    ]
    assert len(action_events) >= 1
    assert action_events[0]["is_heuristic"] is False
