#!/usr/bin/env python3
"""Export PAD-UFES-20 D8 validation predictions from existing checkpoints.

Place next to train_ubuntu.py. No training, Kaggle download, or pretrained
weight download is performed. The original dataset and row order are required:
the supplied baseline checkpoint does not contain a fitted metadata encoder or
split manifest. Reconstructed metrics must match the saved checkpoint.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
METADATA = ["gender", "region", "itch", "grew", "hurt", "changed", "bleed", "elevation"]
PROJECT = Path(__file__).resolve().parent


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=PROJECT)
    p.add_argument("--config", type=Path, default=None,
                   help="Default: <project-root>/config.pad_ufes20.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--checkpoint-template", default=None,
                   help="Path containing {seed}; default uses output_root from JSON")
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--metadata-path", type=Path)
    p.add_argument("--image-root", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("d8_prediction_exports"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--expected-val-rows", type=int, default=460,
                   help="Expected historical count; use 0 to disable count check")
    p.add_argument("--metric-tolerance", type=float, default=1e-6,
                   help="Absolute tolerance for Accuracy, Balanced accuracy and Macro F1")
    p.add_argument("--auc-tolerance", type=float, default=1e-4,
                   help="Separate absolute tolerance for Macro AUC; differences are logged in the audit")
    p.add_argument("--check-only", action="store_true",
                   help="Validate checkpoints, split and encoder; do not run inference")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_project(project):
    project = project.expanduser().resolve()
    for path in (project / "train_ubuntu.py", project / "skin_dataset_explorer" / "baseline_engine.py"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing project source: {path}. Place this script in the project directory.")
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "skin_dataset_explorer"))
    import baseline_engine as engine
    import train_ubuntu as training
    return engine, training


def prepare_frame(config, args, training):
    """Call the same PAD preprocessing helpers, preserving metadata row order."""
    if config.get("active_dataset") != "PAD-UFES-20":
        raise ValueError("This exporter requires active_dataset=PAD-UFES-20")
    dataset = dict(config["datasets"]["PAD-UFES-20"])
    root = (args.dataset_root or Path(dataset["dataset_root"])).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}. Supply --dataset-root with the original dataset.")
    if args.metadata_path:
        dataset["metadata_path"] = str(args.metadata_path.expanduser().resolve())
        if not Path(dataset["metadata_path"]).is_file():
            raise FileNotFoundError(dataset["metadata_path"])
    if args.image_root:
        dataset["image_root"] = str(args.image_root.expanduser().resolve())
        if not Path(dataset["image_root"]).is_dir():
            raise FileNotFoundError(dataset["image_root"])
    metadata_path = training.find_metadata(root, dataset)
    image_root = training.find_image_root(root, dataset.get("image_root"))
    frame = training.normalize_columns(
        training.load_dataset_table(root, metadata_path, "PAD-UFES-20", dataset),
        "PAD-UFES-20", dataset,
    )
    # Save identifiers BEFORE normalize_images replaces img_id with full paths.
    frame = frame.copy()
    frame["__d8_original_img_id"] = frame[dataset["image_col"]].astype(str).map(
        lambda value: Path(value.replace("\\", "/")).name
    )
    frame = training.normalize_images(frame, dataset["image_col"], training.build_image_index(image_root))
    return frame, dataset, Path(metadata_path), str(image_root or "")


def reconstruct(checkpoint, seed, frame, image_root, engine, expected_rows):
    saved = checkpoint["config"]
    allowed = {f.name for f in fields(engine.TrainingConfig)}
    unknown = set(saved) - allowed
    if unknown:
        raise ValueError(f"Checkpoint config differs from project source: {sorted(unknown)}")
    cfg = engine.TrainingConfig(**saved)
    if cfg.dataset_name != "PAD-UFES-20" or cfg.model_key != "late_fusion":
        raise ValueError(f"Not a PAD D8 checkpoint: {cfg.dataset_name}, {cfg.model_key}")
    if int(cfg.seed) != seed:
        raise ValueError(f"Requested seed {seed} but checkpoint seed is {cfg.seed}")
    if list(cfg.metadata_cols) != METADATA:
        raise ValueError(f"D8 requires these 8 fields in order: {METADATA}; got {cfg.metadata_cols}")
    classes = list(checkpoint["classes"])
    if classes != CLASSES:
        raise ValueError(f"Unexpected class order: {classes}; expected {CLASSES}")
    needed = [cfg.image_col, cfg.label_col, "patient_id", "__d8_original_img_id", *cfg.metadata_cols]
    if cfg.group_col:
        needed.append(cfg.group_col)
    missing = sorted(set(needed) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")
    cfg.image_root = image_root
    # Exactly the cleaning and split operations in train_baseline, with the
    # checkpoint's own group_col, seed and validation_fraction.
    clean = frame.dropna(subset=[cfg.label_col]).reset_index(drop=True)
    valid_images = clean[cfg.image_col].map(lambda value: engine._resolve(value, cfg.image_root).is_file())
    removed = int((~valid_images).sum())
    if removed:
        print(f"WARNING: {removed} labelled rows have no image; applying original training filter.", flush=True)
    clean = clean[valid_images].reset_index(drop=True)
    if len(clean) < 4:
        raise ValueError("Fewer than four valid dataset rows")
    if clean["__d8_original_img_id"].duplicated().any():
        raise ValueError("Duplicate img_id in dataset; cannot export unambiguous paired predictions")
    train, valid = engine.split_frame(clean, cfg)
    if expected_rows and len(valid) != expected_rows:
        raise ValueError(f"Validation has {len(valid)} rows, expected {expected_rows}. Check original dataset, "
                         "row order and checkpoint. Do not change the split merely to force 460 rows.")
    if train.empty or valid.empty:
        raise ValueError("Empty training or validation partition")
    train_classes = sorted(train[cfg.label_col].astype(str).unique().tolist())
    if train_classes != classes:
        raise ValueError(f"Reconstructed training classes differ: {train_classes}")
    label_map = {label: index for index, label in enumerate(classes)}
    labels = valid[cfg.label_col].astype(str).map(label_map)
    if labels.isna().any():
        raise ValueError("Validation has labels absent from checkpoint classes")
    if valid["patient_id"].isna().any():
        raise ValueError("Validation has missing patient_id; paired cluster analysis needs real IDs")
    overlap = sorted(set(train.patient_id.dropna().astype(str)) & set(valid.patient_id.dropna().astype(str)))
    if cfg.group_col == "patient_id" and overlap:
        raise ValueError("Patient overlap in a split configured with group_col=patient_id")
    if overlap:
        print(f"WARNING: original split overlaps on {len(overlap)} patients (group_col={cfg.group_col!r}). "
              "Reproducing that split; overlap is recorded in the audit.", flush=True)
    encoder = engine.MetadataEncoder().fit(train[cfg.metadata_cols])
    encoded = encoder.transform(valid[cfg.metadata_cols])
    expected_dim = int(checkpoint["state_dict"]["meta.0.weight"].shape[1])
    if encoded.shape[1] != expected_dim or not np.isfinite(encoded).all():
        raise ValueError(f"Reconstructed metadata invalid: dimension {encoded.shape[1]}, checkpoint {expected_dim}")
    info = {
        "dataset_rows": len(clean), "train_rows": len(train), "validation_rows": len(valid),
        "missing_images": removed, "group_col": cfg.group_col,
        "overlapping_patient_count": len(overlap), "metadata_dimension": expected_dim,
        "metadata_numeric_cols": encoder.numeric_cols, "metadata_categories": encoder.categories,
        "validation_ids_sha256": hashlib.sha256("\n".join(valid["__d8_original_img_id"]).encode()).hexdigest(),
        "reconstruction": "Original preprocessing, split_frame and train-only MetadataEncoder; no saved split manifest",
    }
    return cfg, valid, encoded, labels.to_numpy(dtype=np.int64), info


def verify_metrics(actual, saved, tolerance, auc_tolerance=1e-4):
    compared = {}
    for key in ("Accuracy", "Balanced accuracy", "Macro F1", "Macro AUC"):
        if key not in saved or key not in actual:
            continue
        before, after = float(saved[key]), float(actual[key])
        if not math.isfinite(before):
            continue
        if not math.isfinite(after):
            raise ValueError(f"Export metric {key} is non-finite but checkpoint metric is finite")
        threshold = auc_tolerance if key == "Macro AUC" else tolerance
        difference = after - before
        close_to_original = math.isclose(before, after, rel_tol=0.0, abs_tol=tolerance)
        compared[key] = {"checkpoint": before, "export": after, "difference": difference,
                         "absolute_tolerance": threshold,
                         "status": "within_metric_tolerance" if close_to_original else "within_auc_tolerance"}
        print(f"  {key}: checkpoint={before:.9f}, export={after:.9f}, "
              f"delta={difference:+.9f}, tolerance={threshold:g}", flush=True)
        if not math.isclose(before, after, rel_tol=0.0, abs_tol=threshold):
            raise ValueError(f"Metric mismatch: {key}: checkpoint={before:.9f}, export={after:.9f}. "
                             "No CSV saved for this seed. Check the original data, split and source version.")
        if key == "Macro AUC" and not close_to_original:
            print("  NOTE: small AUC difference accepted under the separate AUC tolerance; "
                  "the observed difference is retained in the audit.", flush=True)
    if "Macro F1" not in compared:
        raise ValueError("Checkpoint lacks a finite Macro F1; cannot verify reconstruction")
    return compared


def prediction_table(valid, cfg, labels, probabilities, seed):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(valid), len(CLASSES)):
        raise ValueError(f"Invalid probability shape: {probabilities.shape}")
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError("Invalid class probabilities")
    prediction = probabilities.argmax(axis=1)
    output = pd.DataFrame({
        "img_id": valid["__d8_original_img_id"].to_numpy(),
        "patient_id": valid["patient_id"].to_numpy(),
        "diagnostic": valid[cfg.label_col].astype(str).to_numpy(),
        "split": "validation", "y_true": labels,
        "true_label": np.asarray(CLASSES)[labels], "y_pred": prediction,
        "predicted_label": np.asarray(CLASSES)[prediction],
    })
    for index, label in enumerate(CLASSES):
        output[f"prob_{label}"] = probabilities[:, index]
    output["model"] = "late_fusion_matched"
    output["seed"] = seed
    return output


def atomic_csv(frame, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.10g")
    temp.replace(path)


def main():
    args = arguments()
    if args.batch_size < 1 or args.num_workers < 0 or args.expected_val_rows < 0:
        raise ValueError("Invalid batch size, workers or expected row count")
    if not math.isfinite(args.metric_tolerance) or args.metric_tolerance < 0:
        raise ValueError("Invalid metric tolerance")
    if not math.isfinite(args.auc_tolerance) or args.auc_tolerance < 0:
        raise ValueError("Invalid AUC tolerance")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")
    engine, training = load_project(args.project_root)
    import torch
    from torch.utils.data import DataLoader

    config_path = (args.config or args.project_root / "config.pad_ufes20.json").expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    template = args.checkpoint_template or str(
        Path(config["output_root"]).expanduser() / "PAD-UFES-20" /
        "pad_d8_reviewer_seed_{seed}" / "late_fusion_matched" / "best_model.pt"
    )
    checkpoints = {seed: Path(template.format(seed=seed)).expanduser().resolve() for seed in args.seeds}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}. Supply --checkpoint-template if it was moved.")
    destination = args.output_dir.expanduser().resolve()
    csv_paths = {seed: destination / "preds" / f"pad_ufes20_seed{seed}_predictions_d8.csv" for seed in args.seeds}
    summary_path = destination / "d8_export_summary.csv"
    zip_path = destination / "d8_predictions.zip"
    targets = list(csv_paths.values()) + [destination / f"d8_seed{s}_audit.json" for s in args.seeds]
    targets += [summary_path, zip_path]
    if not args.check_only and not args.overwrite:
        existing = [str(path) for path in targets if path.exists()]
        if existing:
            raise FileExistsError("Existing output; use --overwrite to replace: " + ", ".join(existing))
    frame, dataset, metadata_path, image_root = prepare_frame(config, args, training)
    frame_image_col = dataset["image_col"]
    available = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(available if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or fix the GPU environment")
    print(f"Device: {device}; torch={torch.__version__}", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    audit_base = {
        "metadata_path": str(metadata_path), "metadata_sha256": sha256(metadata_path),
        "config_path": str(config_path), "class_order": CLASSES,
        "source_sha256": {name: sha256(args.project_root / name) for name in
                          ("train_ubuntu.py", "skin_dataset_explorer/baseline_engine.py")},
        "torch_version": str(torch.__version__), "pandas_version": pd.__version__,
        "sklearn_version": __import__("sklearn").__version__,
    }
    summaries, outputs = [], []
    for seed, checkpoint_path in checkpoints.items():
        print(f"\nSeed {seed}: {checkpoint_path}", flush=True)
        # The uploaded save_checkpoint writes only tensors and basic containers.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "config", "classes", "metrics"):
            if key not in checkpoint:
                raise ValueError(f"Checkpoint is missing {key}: {checkpoint_path}")
        if checkpoint["config"]["image_col"] != frame_image_col:
            raise ValueError("JSON image_col differs from checkpoint; use the original JSON")
        cfg, valid, metadata, labels, audit = reconstruct(
            checkpoint, seed, frame, image_root, engine, args.expected_val_rows,
        )
        engine.seed_everything(seed)
        model = engine.build_model("late_fusion", len(CLASSES), metadata.shape[1], 0, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        print(f"Train={audit['train_rows']}, validation={len(valid)}, metadata_dim={metadata.shape[1]}, "
              f"group_col={cfg.group_col!r}; strict model load OK", flush=True)
        if args.check_only:
            del model, checkpoint
            continue
        cfg.mask_col = None
        _, valid_transform = engine.build_transforms(cfg.image_size)
        ds = engine.make_dataset(valid, cfg, metadata, labels, np.full(len(valid), -1), valid_transform)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")
        model = model.to(device).eval()
        blocks = []
        # The original validation loop uses float32, even if training uses AMP.
        with torch.inference_mode():
            for index, batch in enumerate(loader):
                logits = model(batch["image"].to(device), batch["metadata"].to(device))["logits"]
                blocks.append(torch.softmax(logits, dim=1).cpu().numpy())
                if (index + 1) % 10 == 0:
                    print(f"  batches: {index + 1}/{len(loader)}", flush=True)
        probabilities = np.concatenate(blocks, axis=0)
        table = prediction_table(valid, cfg, labels, probabilities, seed)
        metrics = engine.compute_metrics(labels, probabilities, len(CLASSES))
        comparison = verify_metrics(metrics, checkpoint["metrics"], args.metric_tolerance, args.auc_tolerance)
        csv_paths[seed].parent.mkdir(parents=True, exist_ok=True)
        atomic_csv(table, csv_paths[seed])
        audit.update(audit_base)
        audit.update({"seed": seed, "checkpoint": str(checkpoint_path),
                      "checkpoint_sha256": sha256(checkpoint_path), "saved_training_config": checkpoint["config"],
                      "metrics_comparison": comparison, "csv_sha256": sha256(csv_paths[seed]),
                      "device": str(device), "validation_precision": "float32"})
        audit_path = destination / f"d8_seed{seed}_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        outputs.extend([csv_paths[seed], audit_path])
        summaries.append({"seed": seed, "model": "late_fusion_matched", "rows": len(table),
                          "train_rows": audit["train_rows"], **metrics, "csv": str(csv_paths[seed])})
        print(f"Saved {len(table)} rows; Macro F1={metrics['Macro F1']:.9f}; "
              "checkpoint metrics verified within their recorded tolerances", flush=True)
        del model, checkpoint, loader
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.check_only:
        print("\nCHECK OK. No predictions generated and no output files written.")
        return
    atomic_csv(pd.DataFrame(summaries), summary_path)
    outputs.append(summary_path)
    temp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in outputs:
            archive.write(path, path.relative_to(destination).as_posix())
    temp_zip.replace(zip_path)
    print("\n" + pd.DataFrame(summaries).to_string(index=False))
    print(f"\nDONE: {zip_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
