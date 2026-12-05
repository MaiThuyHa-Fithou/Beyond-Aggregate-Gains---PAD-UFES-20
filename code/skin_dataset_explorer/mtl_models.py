"""Multimodal multi-task models for the skin-lesion baseline project.

The module is deliberately independent from Streamlit and can be imported by
``train_ubuntu.py`` or by the existing baseline engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TaskSpec:
    name: str
    num_classes: int
    weight: float = 1.0


def _torchvision_encoder(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    try:
        from torchvision import models
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Cần cài torchvision để tạo image encoder") from exc

    weights = "DEFAULT" if pretrained else None
    if name == "resnet50":
        net = models.resnet50(weights=weights)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=weights)
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    elif name == "swin_t":
        net = models.swin_t(weights=weights)
        dim = net.head.in_features
        net.head = nn.Identity()
    else:
        raise ValueError(f"Encoder không hỗ trợ: {name}")
    return net, dim


class MetadataEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, output_dim), nn.LayerNorm(output_dim), nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TaskAwareFusion(nn.Module):
    """One attention gate per task over image and clinical tokens."""

    def __init__(self, image_dim: int, metadata_dim: int, hidden_dim: int,
                 tasks: Mapping[str, TaskSpec], dropout: float = 0.2):
        super().__init__()
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        self.metadata_projection = nn.Linear(metadata_dim, hidden_dim)
        self.gates = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, 2)
            ) for name in tasks
        })
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, image_features: Tensor, metadata_features: Tensor) -> Dict[str, Tensor]:
        image_token = self.image_projection(image_features)
        metadata_token = self.metadata_projection(metadata_features)
        joint = torch.cat([image_token, metadata_token], dim=1)
        outputs = {}
        for task, gate in self.gates.items():
            alpha = torch.softmax(gate(joint), dim=1)
            fused = alpha[:, :1] * image_token + alpha[:, 1:] * metadata_token
            outputs[task] = self.dropout(self.norm(fused))
        return outputs


class MultimodalMTLModel(nn.Module):
    """Shared image/metadata encoders with either concatenation or task-aware fusion."""

    def __init__(self, image_encoder: str, metadata_dim: int,
                 tasks: Mapping[str, TaskSpec], fusion: str = "concat",
                 hidden_dim: int = 256, pretrained: bool = True,
                 dropout: float = 0.2):
        super().__init__()
        self.tasks = dict(tasks)
        self.fusion_type = fusion
        self.image_encoder, image_dim = _torchvision_encoder(image_encoder, pretrained)
        self.metadata_encoder = MetadataEncoder(metadata_dim, 128, dropout)

        if fusion == "task_attention":
            self.fusion = TaskAwareFusion(image_dim, 128, hidden_dim, tasks, dropout)
            head_dim = hidden_dim
        elif fusion == "concat":
            self.fusion = nn.Sequential(
                nn.Linear(image_dim + 128, hidden_dim), nn.LayerNorm(hidden_dim),
                nn.GELU(), nn.Dropout(dropout)
            )
            head_dim = hidden_dim
        else:
            raise ValueError("fusion phải là 'concat' hoặc 'task_attention'")

        self.heads = nn.ModuleDict({
            name: nn.Linear(head_dim, spec.num_classes) for name, spec in tasks.items()
        })

    def shared_parameters(self):
        yield from self.image_encoder.parameters()
        yield from self.metadata_encoder.parameters()

    def forward(self, image: Tensor, metadata: Tensor) -> Dict[str, Tensor]:
        image_features = self.image_encoder(image)
        metadata_features = self.metadata_encoder(metadata)
        if self.fusion_type == "task_attention":
            features = self.fusion(image_features, metadata_features)
            return {name: self.heads[name](features[name]) for name in self.tasks}
        shared = self.fusion(torch.cat([image_features, metadata_features], dim=1))
        return {name: head(shared) for name, head in self.heads.items()}


def build_mtl_model(config: Mapping, metadata_dim: int,
                    task_classes: Mapping[str, int]) -> MultimodalMTLModel:
    variant = config.get("mtl_variant", "vanilla")
    fusion = "task_attention" if variant == "task_attention" else "concat"
    weights = config.get("task_weights", {})
    tasks = {name: TaskSpec(name, int(count), float(weights.get(name, 1.0)))
             for name, count in task_classes.items()}
    return MultimodalMTLModel(
        image_encoder=config.get("image_encoder", "efficientnet_b0"),
        metadata_dim=metadata_dim,
        tasks=tasks,
        fusion=fusion,
        hidden_dim=int(config.get("fusion_dim", 256)),
        pretrained=bool(config.get("pretrained", True)),
        dropout=float(config.get("dropout", 0.2)),
    )
