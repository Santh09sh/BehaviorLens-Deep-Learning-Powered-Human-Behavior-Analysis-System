"""Reproducible training script for CompactSTGCN on video-disjoint HMDB51 skeletons."""

from __future__ import annotations

import argparse
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.analysis.action_classifier import CompactSTGCN
from src.pose.base import resolve_torch_device
from training.datasets import (
    SkeletonSequenceDataset,
    load_processed_split,
    prepare_hmdb51_subset,
)
from training.evaluate import evaluate_model_on_split


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_stgcn_from_npz(
    npz_path: Path,
    checkpoint_path: Path,
    *,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.25,
    seed: int = 42,
    device: str = "auto",
    dataset_label: str = "HMDB51-4class-split1",
) -> dict[str, Any]:
    """Train CompactSTGCN, select best val macro-F1 checkpoint, and evaluate on test split."""
    _set_seed(seed)
    resolved_device, _ = resolve_torch_device(device)

    train_split = load_processed_split(npz_path, "train")
    class_names = train_split.class_names
    num_classes = len(class_names)

    train_ds = SkeletonSequenceDataset(
        train_split.x,
        train_split.mask,
        train_split.y,
        augment=True,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    # Compute inverse-frequency class weights cleanly
    counts = np.bincount(train_split.y, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    inv_weights = counts.sum() / (num_classes * counts)
    class_weights = torch.from_numpy(inv_weights).to(resolved_device)

    model = CompactSTGCN(
        num_classes=num_classes,
        in_channels=int(train_split.x.shape[1]),
        dropout=dropout,
    ).to(resolved_device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_f1 = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for seq_b, mask_b, y_b in train_loader:
            seq_b = seq_b.to(resolved_device)
            mask_b = mask_b.to(resolved_device)
            y_b = y_b.to(resolved_device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(seq_b, mask_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(y_b)
            total_items += len(y_b)

        scheduler.step()
        val_metrics = evaluate_model_on_split(
            model,
            npz_path,
            split_name="val",
            device=resolved_device,
            aggregate_by_clip=True,
        )
        val_f1 = float(val_metrics["macro_f1"])
        avg_loss = total_loss / max(1, total_items)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_f1,
            }
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    assert best_state is not None
    model.load_state_dict(best_state)

    val_final = evaluate_model_on_split(
        model, npz_path, split_name="val", device=resolved_device, aggregate_by_clip=True
    )
    test_final = evaluate_model_on_split(
        model, npz_path, split_name="test", device=resolved_device, aggregate_by_clip=True
    )

    metadata = {
        "model_version": "compact_stgcn_v1",
        "dataset": dataset_label,
        "window_size": int(train_split.x.shape[2]),
        "best_epoch": best_epoch,
        "epochs": epochs,
        "seed": seed,
        "trained_device": resolved_device,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "val_metrics": val_final,
        "test_metrics": test_final,
    }

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "class_names": class_names,
            "in_channels": int(train_split.x.shape[1]),
            "dropout": dropout,
            "metadata": metadata,
        },
        ckpt_path,
    )

    report_path = ckpt_path.with_name(f"{ckpt_path.stem}_eval.json")
    report_path.write_text(
        json.dumps({"metadata": metadata, "history": history}, indent=2),
        encoding="utf-8",
    )
    return {"checkpoint_path": str(ckpt_path), "report_path": str(report_path), **metadata}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train CompactSTGCN on HMDB51 subset.")
    parser.add_argument(
        "--pkl-path",
        type=Path,
        default=Path("data/raw/hmdb51_2d.pkl"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("models/stgcn_actions.pt"),
    )
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    npz_path = prepare_hmdb51_subset(
        args.pkl_path,
        args.processed_dir,
        split_id=args.split_id,
        window_size=args.window_size,
        seed=args.seed,
    )
    summary = train_stgcn_from_npz(
        npz_path,
        args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        dataset_label=f"HMDB51-4class-split{args.split_id}",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
