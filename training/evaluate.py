"""Evaluation metrics (confusion matrix, macro precision/recall/F1) for CompactSTGCN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.action_classifier import CompactSTGCN
from src.pose.base import resolve_torch_device
from training.datasets import load_processed_split


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute confusion matrix, accuracy, per-class metrics, and macro P/R/F1."""
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return {
        "total_samples": total,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(sum(precisions) / max(1, num_classes), 4),
        "macro_recall": round(sum(recalls) / max(1, num_classes), 4),
        "macro_f1": round(sum(f1s) / max(1, num_classes), 4),
        "class_names": class_names,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model_on_split(
    model: CompactSTGCN,
    npz_path: Path,
    *,
    split_name: str = "test",
    device: str = "cpu",
    aggregate_by_clip: bool = True,
) -> dict[str, Any]:
    """Evaluate a CompactSTGCN model on a processed split with optional clip-level pooling."""
    split = load_processed_split(npz_path, split_name)
    if len(split.y) == 0:
        raise ValueError(f"Split '{split_name}' in {npz_path} is empty.")

    model.eval()
    x_t = torch.from_numpy(split.x).to(device)
    m_t = torch.from_numpy(split.mask).to(device)

    probs_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(split.y), 128):
            logits = model(x_t[start : start + 128], m_t[start : start + 128])
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_chunks.append(probs)
    all_probs = np.concatenate(probs_chunks, axis=0)

    if not aggregate_by_clip:
        preds = np.argmax(all_probs, axis=1)
        return compute_classification_metrics(split.y, preds, split.class_names)

    # Pool window probabilities by clip_id so multi-window clips count once
    clip_probs: dict[str, list[np.ndarray]] = {}
    clip_labels: dict[str, int] = {}
    for cid, prob, lbl in zip(split.clip_ids, all_probs, split.y.tolist()):
        clip_probs.setdefault(cid, []).append(prob)
        clip_labels[cid] = lbl

    ordered_cids = sorted(clip_probs.keys())
    y_true = np.asarray([clip_labels[cid] for cid in ordered_cids], dtype=np.int64)
    y_pred = np.asarray(
        [int(np.argmax(np.mean(clip_probs[cid], axis=0))) for cid in ordered_cids],
        dtype=np.int64,
    )
    metrics = compute_classification_metrics(y_true, y_pred, split.class_names)
    metrics["evaluation_unit"] = "clip_level"
    metrics["split_name"] = split_name
    return metrics


def evaluate_checkpoint(
    checkpoint_path: Path,
    npz_path: Path,
    *,
    split_name: str = "test",
    device: str = "auto",
) -> dict[str, Any]:
    resolved_device, _ = resolve_torch_device(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = list(ckpt["class_names"])
    model = CompactSTGCN(
        num_classes=len(class_names),
        in_channels=int(ckpt.get("in_channels", 5)),
        dropout=float(ckpt.get("dropout", 0.25)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(resolved_device)

    metrics = evaluate_model_on_split(
        model,
        npz_path,
        split_name=split_name,
        device=resolved_device,
        aggregate_by_clip=True,
    )
    metrics["checkpoint_path"] = str(checkpoint_path)
    metrics["device"] = resolved_device
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate CompactSTGCN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-npz", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_checkpoint(
        args.checkpoint,
        args.dataset_npz,
        split_name=args.split,
        device=args.device,
    )
    print(json.dumps(report, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
