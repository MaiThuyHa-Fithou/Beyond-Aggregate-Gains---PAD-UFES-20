"""Integration helpers for the existing train_ubuntu.py entry point."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Mapping, Optional

from .mtl_models import build_mtl_model
from .mtl_trainer import run_training


MTL_VARIANTS = ("vanilla", "uncertainty", "gradnorm", "pcgrad", "cagrad", "task_attention")


def add_mtl_arguments(parser):
    group = parser.add_argument_group("Multi-task learning")
    group.add_argument("--mtl-variant", choices=MTL_VARIANTS)
    group.add_argument("--auxiliary-tasks", nargs="+",
                       choices=("malignancy", "age_group", "sex", "site", "symptoms"))
    group.add_argument("--resume", help="Checkpoint last.pth/best.pth để tiếp tục")
    group.add_argument("--run-all-mtl", action="store_true",
                       help="Chạy lần lượt toàn bộ biến thể MTL")
    return parser


def apply_mtl_cli_overrides(config: dict, args) -> dict:
    result = deepcopy(config)
    if getattr(args, "mtl_variant", None):
        result["mtl_variant"] = args.mtl_variant
    if getattr(args, "auxiliary_tasks", None):
        result["auxiliary_tasks"] = args.auxiliary_tasks
    return result


def run_prepared_mtl(config: Mapping, train_loader, val_loader,
                     metadata_dim: int, task_classes: Mapping[str, int],
                     class_weights: Optional[Mapping] = None,
                     resume: Optional[str] = None):
    dataset = str(config["active_dataset"]).replace(" ", "_").replace("/", "_")
    variant = config.get("mtl_variant", "vanilla")
    output = Path(config.get("output_root", "outputs")) / dataset / f"mtl_{variant}"
    model = build_mtl_model(config, metadata_dim, task_classes)
    return run_training(model, train_loader, val_loader, config, output,
                        class_weights=class_weights, resume=resume)


def run_all_prepared_mtl(config: Mapping, train_loader, val_loader,
                         metadata_dim: int, task_classes: Mapping[str, int],
                         class_weights: Optional[Mapping] = None):
    results = {}
    for variant in MTL_VARIANTS:
        experiment = deepcopy(dict(config))
        experiment["mtl_variant"] = variant
        print(f"\n===== MTL VARIANT: {variant} =====", flush=True)
        results[variant] = run_prepared_mtl(
            experiment, train_loader, val_loader, metadata_dim,
            task_classes, class_weights=class_weights,
        )
    return results
