"""Compact ST-GCN-inspired skeleton sequence classifier for bounded activity recognition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pose.schema import CANONICAL_JOINT_ORDER, COCO_SKELETON_EDGES


def build_coco17_spatial_graph() -> torch.Tensor:
    """Build 3-partition normalized adjacency tensor (3, 17, 17) for COCO-17 topology.

    Partitions:
      0: self-connections
      1: centripetal edges (toward hip center)
      2: centrifugal edges (away from hip center)
    """
    num_nodes = len(CANONICAL_JOINT_ORDER)
    name_to_idx = {name: i for i, name in enumerate(CANONICAL_JOINT_ORDER)}

    # Approximate topological hop distance from hip/pelvis root for spatial partitioning.
    root_dist = {
        "left_hip": 0,
        "right_hip": 0,
        "left_shoulder": 1,
        "right_shoulder": 1,
        "left_knee": 1,
        "right_knee": 1,
        "left_elbow": 2,
        "right_elbow": 2,
        "left_ankle": 2,
        "right_ankle": 2,
        "left_ear": 2,
        "right_ear": 2,
        "left_wrist": 3,
        "right_wrist": 3,
        "left_eye": 3,
        "right_eye": 3,
        "nose": 4,
    }

    a_self = np.eye(num_nodes, dtype=np.float32)
    a_in = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    a_out = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    for u_name, v_name in COCO_SKELETON_EDGES:
        u = name_to_idx[u_name]
        v = name_to_idx[v_name]
        du = root_dist[u_name]
        dv = root_dist[v_name]
        if du == dv:
            a_in[u, v] = 1.0
            a_in[v, u] = 1.0
        elif du < dv:
            # u is closer to root than v
            a_in[u, v] = 1.0  # inward to u from v
            a_out[v, u] = 1.0  # outward to v from u
        else:
            a_in[v, u] = 1.0
            a_out[u, v] = 1.0

    def _row_normalize(mat: np.ndarray) -> np.ndarray:
        row_sum = mat.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0.0] = 1.0
        return mat / row_sum

    stacked = np.stack(
        [_row_normalize(a_self), _row_normalize(a_in), _row_normalize(a_out)],
        axis=0,
    )
    return torch.from_numpy(stacked)


class SpatialGraphConv(nn.Module):
    """Spatial graph convolution across K adjacency partitions."""

    def __init__(self, in_channels: int, out_channels: int, num_partitions: int = 3) -> None:
        super().__init__()
        self.num_partitions = num_partitions
        self.proj = nn.Conv2d(in_channels, out_channels * num_partitions, kernel_size=1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V), adj: (K, V, V)
        b, _, t, v = x.shape
        x_proj = self.proj(x)
        x_proj = x_proj.view(b, self.num_partitions, -1, t, v)
        # Contract over partition K and source node V -> target node W
        return torch.einsum("bkctv,kvw->bctw", x_proj, adj)


class STGCNBlock(nn.Module):
    """Residual spatial-temporal graph convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_nodes: int = 17,
        *,
        stride: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.edge_importance = nn.Parameter(torch.ones(3, num_nodes, num_nodes))
        self.gcn = SpatialGraphConv(in_channels, out_channels, num_partitions=3)
        self.bn_spatial = nn.BatchNorm2d(out_channels)
        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                padding=(4, 0),
                stride=(stride, 1),
            ),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels and stride == 1:
            self.residual: nn.Module = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        weighted_adj = adj * self.edge_importance
        y = F.relu(self.bn_spatial(self.gcn(x, weighted_adj)))
        y = self.dropout(self.tcn(y))
        return F.relu(y + res)


class CompactSTGCN(nn.Module):
    """Lightweight ST-GCN-inspired classifier tailored for local RTX 4060 / CPU inference."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        self.register_buffer("adj", build_coco17_spatial_graph())
        self.input_bn = nn.BatchNorm1d(in_channels * 17)
        self.layer1 = STGCNBlock(in_channels, 32, dropout=dropout * 0.5)
        self.layer2 = STGCNBlock(32, 64, stride=2, dropout=dropout)
        self.layer3 = STGCNBlock(64, 96, stride=2, dropout=dropout)
        self.head = nn.Linear(96, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        joint_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T, V), joint_mask: (B, T, V)
        b, c, t, v = x.shape
        if joint_mask is not None:
            x = x * joint_mask.unsqueeze(1)

        # Normalize per-channel-joint trajectory cleanly
        x_flat = x.permute(0, 1, 3, 2).contiguous().view(b, c * v, t)
        x_norm = self.input_bn(x_flat).view(b, c, v, t).permute(0, 1, 3, 2).contiguous()
        if joint_mask is not None:
            x_norm = x_norm * joint_mask.unsqueeze(1)

        h = self.layer1(x_norm, self.adj)
        h = self.layer2(h, self.adj)
        h = self.layer3(h, self.adj)

        # Masked global average pool when joint_mask is provided
        if joint_mask is not None:
            # Downsample mask temporally to match stride-4 feature map
            pooled_mask = F.avg_pool2d(
                joint_mask.unsqueeze(1),
                kernel_size=(4, 1),
                stride=(4, 1),
                ceil_mode=True,
            )
            if pooled_mask.shape[2] != h.shape[2]:
                pooled_mask = F.interpolate(
                    pooled_mask, size=(h.shape[2], v), mode="nearest"
                )
            weights = (pooled_mask > 0.05).float()
            denom = weights.sum(dim=(2, 3)).clamp(min=1.0)
            feat = (h * weights).sum(dim=(2, 3)) / denom
        else:
            feat = h.mean(dim=(2, 3))

        return self.head(feat)


@dataclass(frozen=True)
class ActionPrediction:
    """Temporal action prediction with uncalibrated score vector and model status."""

    label: str
    score: float
    scores_by_class: dict[str, float]
    model_version: str
    is_model_backed: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "scores_by_class": {
                k: round(float(v), 4) for k, v in self.scores_by_class.items()
            },
            "model_version": self.model_version,
            "is_model_backed": self.is_model_backed,
            "reason": self.reason,
        }


class ActionClassifier:
    """Wrapper loading a verified CompactSTGCN checkpoint for temporal inference."""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        *,
        confidence_threshold: float = 0.45,
        min_valid_frames: int = 12,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.confidence_threshold = confidence_threshold
        self.min_valid_frames = min_valid_frames
        self.requested_device = device

        self._model: CompactSTGCN | None = None
        self._class_names: list[str] = []
        self._device: str = "cpu"
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    def load(self) -> bool:
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            return False

        from src.pose.base import resolve_torch_device

        resolved_device, _ = resolve_torch_device(self.requested_device)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        class_names = list(ckpt["class_names"])
        in_channels = int(ckpt.get("in_channels", 5))
        dropout = float(ckpt.get("dropout", 0.25))

        model = CompactSTGCN(
            num_classes=len(class_names),
            in_channels=in_channels,
            dropout=dropout,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(resolved_device)
        model.eval()

        self._model = model
        self._class_names = class_names
        self._device = resolved_device
        self._metadata = dict(ckpt.get("metadata", {}))
        return True

    def metadata(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "device": self._device,
            "class_names": self._class_names,
            "confidence_threshold": self.confidence_threshold,
            "min_valid_frames": self.min_valid_frames,
            **self._metadata,
        }

    def predict(
        self,
        sequence: np.ndarray,
        joint_mask: np.ndarray,
        *,
        valid_frame_count: int | None = None,
    ) -> ActionPrediction:
        """Predict an action label + uncalibrated score vector or return 'unknown'."""
        if self._model is None:
            return ActionPrediction(
                label="unknown",
                score=0.0,
                scores_by_class={},
                model_version="stgcn_unloaded",
                is_model_backed=False,
                reason="no_trained_temporal_checkpoint_loaded",
            )

        if valid_frame_count is not None and valid_frame_count < self.min_valid_frames:
            return ActionPrediction(
                label="unknown",
                score=0.0,
                scores_by_class={},
                model_version=str(self._metadata.get("model_version", "compact_stgcn")),
                is_model_backed=True,
                reason=f"insufficient_valid_frames ({valid_frame_count} < {self.min_valid_frames})",
            )

        x_t = torch.from_numpy(sequence).unsqueeze(0).to(self._device)
        m_t = torch.from_numpy(joint_mask).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(x_t, m_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        scores = {
            name: float(probs[idx]) for idx, name in enumerate(self._class_names)
        }
        best_idx = int(np.argmax(probs))
        best_label = self._class_names[best_idx]
        best_score = float(probs[best_idx])

        model_ver = str(self._metadata.get("model_version", "compact_stgcn"))
        if best_score < self.confidence_threshold:
            return ActionPrediction(
                label="unknown",
                score=best_score,
                scores_by_class=scores,
                model_version=model_ver,
                is_model_backed=True,
                reason=f"below_confidence_threshold ({best_score:.2f} < {self.confidence_threshold:.2f})",
            )

        return ActionPrediction(
            label=best_label,
            score=best_score,
            scores_by_class=scores,
            model_version=model_ver,
            is_model_backed=True,
            reason=None,
        )
