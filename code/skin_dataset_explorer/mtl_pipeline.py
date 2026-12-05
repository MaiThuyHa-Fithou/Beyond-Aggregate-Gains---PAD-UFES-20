"""Bridge between the original baseline data preparation and the MTL modules.

This module keeps patient/lesion-aware splitting, fits metadata preprocessing on
the training partition only, masks missing auxiliary labels with -1, and removes
an auxiliary label's source column from the metadata input to prevent leakage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from .baseline_engine import (MetadataEncoder, TrainingConfig, _resolve,
                              build_transforms, split_frame)
from .mtl_dataset_profiles import derive_targets, task_classes_from_mappings
from .mtl_models import build_mtl_model
from .mtl_trainer import run_training


MTL_VARIANTS = ("vanilla", "uncertainty", "gradnorm", "pcgrad", "cagrad", "task_attention")

DATASET_ALIASES = {
    "SIIM-ISIC 2020 / ISIC 2020": "SIIM-ISIC 2020",
    "SIIM_ISIC_2020 / ISIC 2020": "SIIM-ISIC 2020",
    "ISIC 2020": "SIIM-ISIC 2020",
    "HAM10000_CLASSIFICATION": "HAM10000",
}

# These columns generate auxiliary targets. They must not simultaneously be
# passed into the metadata encoder, otherwise the auxiliary task is trivial.
AUXILIARY_SOURCE_COLUMNS = {
    "PAD-UFES-20": {
        "age_group": ["age"], "sex": ["gender"], "site": ["region"],
        "symptoms": ["itch", "grew", "hurt", "changed", "bleed", "elevation"],
    },
    "HAM10000": {
        "age_group": ["age"], "sex": ["sex"], "site": ["localization"],
    },
    "SIIM-ISIC 2020": {
        "age_group": ["age_approx"], "sex": ["sex"],
        "site": ["anatom_site_general_challenge"],
    },
    "ISIC 2024": {
        "age_group": ["age_approx"], "sex": ["sex"],
        "site": ["anatom_site_general"],
    },
    "ISIC 2019": {
        "age_group": ["age_approx"], "sex": ["sex"],
        "site": ["anatom_site_general"],
    },
}

DEFAULT_AUXILIARY_TASKS = {
    "PAD-UFES-20": ["malignancy", "age_group"],
    "HAM10000": ["malignancy", "age_group"],
    "SIIM-ISIC 2020": ["age_group"],
    "ISIC 2019": ["malignancy"],
    "ISIC 2024": ["age_group"],
}


def canonical_dataset_name(name: str) -> str:
    return DATASET_ALIASES.get(name, name)


def _build_dataset(frame: pd.DataFrame, image_col: str, image_root: str,
                   metadata: np.ndarray, task_columns: Mapping[str, str], transform):
    import torch
    from torch.utils.data import Dataset

    class MTLSkinDataset(Dataset):
        def __len__(self):
            return len(frame)

        def __getitem__(self, index):
            row = frame.iloc[index]
            image_path = _resolve(row[image_col], image_root)
            with Image.open(image_path) as source:
                image = transform(source.convert("RGB"))
            targets = {
                task: torch.tensor(int(row[column]), dtype=torch.long)
                for task, column in task_columns.items()
            }
            return {
                "image": image,
                "metadata": torch.tensor(metadata[index], dtype=torch.float32),
                "targets": targets,
            }

    return MTLSkinDataset()


def _class_weights(frame: pd.DataFrame, task_columns: Mapping[str, str],
                   task_classes: Mapping[str, int]):
    import torch

    output = {}
    for task, column in task_columns.items():
        values = frame[column].to_numpy(dtype="int64")
        values = values[values >= 0]
        counts = np.bincount(values, minlength=task_classes[task])
        weights = len(values) / (len(counts) * np.maximum(counts, 1))
        output[task] = torch.tensor(weights, dtype=torch.float32)
    return output


def prepare_mtl_data(frame: pd.DataFrame, dataset_name: str, dataset_cfg: Mapping,
                     config: Mapping, auxiliary_tasks: Sequence[str] | None = None):
    """Create task-aware loaders and mappings from the normalized base frame."""
    import torch
    from torch.utils.data import DataLoader

    canonical = canonical_dataset_name(dataset_name)
    requested_aux = list(auxiliary_tasks or config.get("auxiliary_tasks")
                         or DEFAULT_AUXILIARY_TASKS.get(canonical, []))
    requested = ["diagnosis"] + [name for name in requested_aux if name != "diagnosis"]
    enriched, mappings = derive_targets(frame, canonical, requested)

    # Keep valid images and main labels before patient-aware split.
    enriched = enriched[enriched["task_diagnosis"].ge(0)].copy()
    enriched = enriched[enriched[dataset_cfg["image_col"]].map(
        lambda value: _resolve(value, str(dataset_cfg.get("image_root", ""))).is_file()
    )].reset_index(drop=True)
    if len(enriched) < 4:
        raise ValueError("MTL cần ít nhất 4 ảnh có nhãn chẩn đoán hợp lệ.")

    split_cfg = TrainingConfig(
        dataset_name=dataset_name,
        image_col=dataset_cfg["image_col"],
        label_col="task_diagnosis",
        image_root=str(dataset_cfg.get("image_root", "")),
        model_key="late_fusion",
        metadata_cols=list(dataset_cfg.get("metadata_cols", [])),
        group_col=dataset_cfg.get("group_col"),
        validation_fraction=float(config.get("validation_fraction", 0.2)),
        seed=int(config.get("seed", 42)),
    )
    train_df, val_df = split_frame(enriched, split_cfg)

    task_classes = task_classes_from_mappings(mappings)
    task_columns = {task: f"task_{task}" for task in task_classes
                    if f"task_{task}" in enriched.columns}
    # Remove tasks without at least two labels represented in the training set.
    task_columns = {
        task: column for task, column in task_columns.items()
        if train_df.loc[train_df[column].ge(0), column].nunique() >= 2
    }
    task_classes = {task: task_classes[task] for task in task_columns}
    if "diagnosis" not in task_columns:
        raise ValueError("Training split không có đủ hai lớp cho task diagnosis.")

    excluded = set()
    for task in task_columns:
        excluded.update(AUXILIARY_SOURCE_COLUMNS.get(canonical, {}).get(task, []))
    metadata_cols = [column for column in dataset_cfg.get("metadata_cols", [])
                     if column in train_df.columns and column not in excluded]
    print("MTL tasks:", task_classes)
    print("MTL metadata (sau chống rò rỉ):", metadata_cols)

    if metadata_cols:
        encoder = MetadataEncoder().fit(train_df[metadata_cols])
        meta_train = encoder.transform(train_df[metadata_cols])
        meta_val = encoder.transform(val_df[metadata_cols])
    else:
        # A constant placeholder lets image-dominant MTL run on datasets whose
        # available metadata fields are all used as auxiliary targets.
        encoder = None
        meta_train = np.zeros((len(train_df), 1), dtype="float32")
        meta_val = np.zeros((len(val_df), 1), dtype="float32")

    train_transform, val_transform = build_transforms(int(config.get("image_size", 224)))
    image_root = str(dataset_cfg.get("image_root", ""))
    train_ds = _build_dataset(train_df, dataset_cfg["image_col"], image_root,
                              meta_train, task_columns, train_transform)
    val_ds = _build_dataset(val_df, dataset_cfg["image_col"], image_root,
                            meta_val, task_columns, val_transform)
    workers = max(0, int(config.get("num_workers", 2)))
    options = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_ds, batch_size=int(config.get("batch_size", 16)),
                              shuffle=True, **options)
    val_loader = DataLoader(val_ds, batch_size=int(config.get("batch_size", 16)),
                            shuffle=False, **options)
    weights = _class_weights(train_df, task_columns, task_classes) \
        if config.get("class_weighted_loss", True) else None
    clean_mappings = {task: mappings[task] for task in task_columns}
    return train_loader, val_loader, meta_train.shape[1], task_classes, weights, clean_mappings


def run_mtl_experiment(frame: pd.DataFrame, dataset_name: str,
                       dataset_cfg: Mapping, config: Mapping,
                       output_dir: str | Path, variant: str,
                       auxiliary_tasks: Sequence[str] | None = None,
                       resume: str | None = None):
    if variant not in MTL_VARIANTS:
        raise ValueError(f"MTL variant không hỗ trợ: {variant}")
    experiment = dict(config)
    experiment["active_dataset"] = dataset_name
    experiment["mtl_variant"] = variant
    train_loader, val_loader, metadata_dim, task_classes, weights, mappings = \
        prepare_mtl_data(frame, dataset_name, dataset_cfg, experiment, auxiliary_tasks)
    model = build_mtl_model(experiment, metadata_dim, task_classes)
    output_dir = Path(output_dir)
    history = run_training(model, train_loader, val_loader, experiment,
                           output_dir, class_weights=weights, resume=resume)
    (output_dir / "task_mappings.json").write_text(
        json.dumps(mappings, ensure_ascii=False, indent=2), encoding="utf-8")
    flat_rows = []
    for row in history:
        flat = {"epoch": row["epoch"]}
        flat.update({f"train_{key}": value for key, value in row["train"].items()})
        flat.update({f"val_{key}": value for key, value in row["validation"].items()})
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(output_dir / "history.csv", index=False)
    pd.DataFrame(flat_rows).to_excel(output_dir / "results.xlsx", index=False)
    score_key = "diagnosis_macro_f1"
    best = max(history, key=lambda row: row["validation"].get(score_key, -1.0))
    return {
        "best_epoch": best["epoch"],
        "metrics": best["validation"],
        "tasks": task_classes,
        "mappings": mappings,
        "output_dir": str(output_dir),
    }
