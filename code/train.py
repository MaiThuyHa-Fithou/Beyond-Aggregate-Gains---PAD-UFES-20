#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
MODULE_ROOT = PROJECT_ROOT / "skin_dataset_explorer"
sys.path.insert(0, str(MODULE_ROOT))

from baseline_engine import TrainingConfig, save_checkpoint, train_baseline
from baseline_reports import build_training_docx, build_training_pdf, build_training_xlsx
from kaggle_source import download_kaggle
from skin_dataset_explorer.mtl_pipeline import MTL_VARIANTS, run_mtl_experiment


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MODEL_LABELS = {
    "resnet50": "Image-only CNN (ResNet-50)",
    "efficientnet_b0": "Image-only EfficientNet-B0",
    "swin_t": "Image-only Swin-T",
    "metadata_mlp": "Metadata-only MLP",
    "late_fusion": "Image + metadata late fusion",
    "late_fusion_matched": "Late fusion matched to 8 leakage-safe MTL fields",
    "multitask": "Multi-task classification",
    "mtl": "Advanced multimodal multi-task learning",
    "segmentation_classification": "Segmentation + classification",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Skin lesion baselines for Ubuntu/NVIDIA GPU")
    parser.add_argument("--config", default="config.ubuntu.json", help="Đường dẫn file JSON cấu hình")
    parser.add_argument("--models", nargs="+", choices=MODEL_LABELS, help="Ghi đè danh sách model")
    parser.add_argument("--epochs", type=int, help="Ghi đè số epoch")
    parser.add_argument("--batch-size", type=int, help="Ghi đè batch size")
    parser.add_argument("--seed", type=int, help="Ghi đè seed và phép chia train/validation")
    parser.add_argument("--experiment-name",
                        help="Tên thư mục thí nghiệm để tránh ghi đè giữa seed/ablation")
    parser.add_argument("--force", action="store_true", help="Chạy lại cả model đã thành công")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra dữ liệu/cấu hình")
    parser.add_argument("--mtl-variant", choices=MTL_VARIANTS,
                        help="Biến thể MTL; mặc định đọc từ JSON hoặc vanilla")
    parser.add_argument("--mtl-backbone", choices=["resnet50", "efficientnet_b0", "swin_t"],
                        help="Image encoder dùng trong MTL")
    parser.add_argument("--auxiliary-tasks", nargs="+",
                        choices=["malignancy", "age_group", "sex", "site", "symptoms"],
                        help="Danh sách task phụ MTL")
    parser.add_argument("--run-all-mtl", action="store_true",
                        help="Chạy toàn bộ vanilla/uncertainty/gradnorm/PCGrad/CAGrad/task-attention")
    parser.add_argument("--resume", help="Checkpoint MTL last.pth hoặc best.pth để tiếp tục")
    return parser.parse_args()


def safe_name(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))


def read_table(path, nrows=None):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, nrows=nrows)
    return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", nrows=nrows)


def table_columns(path):
    try:
        return read_table(path, nrows=3).columns.tolist()
    except Exception:
        return []


def load_dataset_table(root, metadata_path, active_dataset, cfg):
    """Load one metadata table, or merge ISIC 2019 metadata with Ground Truth."""
    frame = read_table(metadata_path)
    if active_dataset != "ISIC 2019":
        return frame

    onehot = {"MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"}
    if len(onehot.intersection(frame.columns)) >= 2:
        labels = frame
        metadata = None
    else:
        labels = None
        metadata = frame

    candidates = [
        path for path in Path(root).rglob("*")
        if path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls"}
        and path.resolve() != Path(metadata_path).resolve()
    ]
    for path in candidates:
        columns = set(table_columns(path))
        if labels is None and len(onehot.intersection(columns)) >= 2:
            labels = read_table(path)
            print("ISIC 2019 Ground Truth:", path)
        if metadata is None and {"image", "sex"}.issubset(columns):
            metadata = read_table(path)
            print("ISIC 2019 metadata:", path)

    if labels is None:
        raise FileNotFoundError(
            "Không tìm thấy ISIC 2019 Ground Truth chứa các cột MEL/NV/BCC/AK/BKL/DF/VASC/SCC."
        )
    image_col = cfg["image_col"]
    if image_col not in labels.columns:
        for alias in ("image", "image_id", "isic_id"):
            if alias in labels.columns:
                labels = labels.rename(columns={alias: image_col})
                break
    if metadata is None:
        return labels
    # Some mirrors use "anatomical_site_general" while the official naming
    # used by the pipeline is "anatom_site_general".
    if "anatomical_site_general" in metadata.columns and "anatom_site_general" not in metadata.columns:
        metadata = metadata.rename(columns={"anatomical_site_general": "anatom_site_general"})
    if image_col not in metadata.columns:
        for alias in ("image", "image_id", "isic_id"):
            if alias in metadata.columns:
                metadata = metadata.rename(columns={alias: image_col})
                break
    metadata = metadata.drop_duplicates(subset=[image_col])
    label_columns = [image_col] + [column for column in onehot if column in labels.columns]
    merged = metadata.merge(labels[label_columns], on=image_col, how="inner", validate="one_to_one")
    print(f"ISIC 2019 merged metadata + Ground Truth: {len(merged):,} rows")
    return merged


def find_metadata(root, cfg):
    preferred = cfg.get("metadata_path")
    if preferred and Path(preferred).is_file():
        return Path(preferred)
    candidates = [p for p in Path(root).rglob("*") if p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls"}]
    if not candidates:
        raise FileNotFoundError(f"Không tìm thấy metadata trong {root}")
    image_names = {cfg["image_col"], "image", "image_name", "image_id", "isic_id", "img_id"}
    label_names = {cfg["label_col"], "target", "malignant", "diagnostic", "diagnosis", "dx"}

    def score(path):
        columns = set(table_columns(path)); name = path.name.lower()
        points = 4 * bool(columns & image_names) + 6 * bool(columns & label_names)
        points += 2 * sum(c in columns for c in cfg.get("metadata_cols", []))
        points += 3 * ("train" in name) + 2 * ("metadata" in name)
        points -= 20 * ("submission" in name)
        return points, path.stat().st_size

    ranked = sorted(candidates, key=score, reverse=True)
    print("Metadata candidates:")
    for path in ranked[:5]:
        print(" ", score(path), path)
    if score(ranked[0])[0] <= 0:
        raise RuntimeError("Không xác định được metadata phù hợp; hãy đặt metadata_path thủ công.")
    return ranked[0]


def find_image_root(root, preferred=None):
    if preferred and Path(preferred).is_dir():
        return Path(preferred)
    counts = []
    for current, _, files in os.walk(root):
        count = sum(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in files)
        if count:
            counts.append((Path(current), count))
    counts.sort(key=lambda item: -item[1])
    print("Image directories:")
    for path, count in counts[:10]:
        print(f"  {count:>10,}  {path}")
    return counts[0][0] if counts else None


def build_image_index(root):
    index = {}
    if root is None:
        return index
    for current, _, files in os.walk(root):
        for name in files:
            if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            path = Path(current) / name
            index.setdefault(path.name, path)
            index.setdefault(path.stem, path)
    return index


def normalize_images(frame, image_col, index):
    paths = []
    found = 0
    for value in frame[image_col].astype(str):
        raw = Path(value.replace("\\", "/")).name
        path = index.get(raw) or index.get(Path(raw).stem)
        paths.append(str(path) if path else value)
        found += int(path is not None)
    frame = frame.copy(); frame[image_col] = paths
    print(f"Khớp ảnh: {found:,}/{len(frame):,}")
    return frame


def normalize_columns(frame, active_dataset, cfg):
    aliases = {"target": ["malignant"], "diagnosis": ["diagnostic", "dx"]}
    if cfg["label_col"] not in frame.columns:
        for alias in aliases.get(cfg["label_col"], []):
            if alias in frame.columns:
                cfg["label_col"] = alias
                print("Dùng cột nhãn thay thế:", alias)
                break
    onehot = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    if active_dataset == "ISIC 2019" and cfg["label_col"] not in frame.columns:
        available = [c for c in onehot if c in frame.columns]
        if available:
            scores = frame[available].apply(pd.to_numeric, errors="coerce").fillna(0)
            frame["diagnosis"] = scores.idxmax(axis=1)
            # Ground Truth may contain UNK-only/all-zero rows. They must not be
            # silently mapped to MEL by idxmax.
            frame.loc[scores.max(axis=1).le(0), "diagnosis"] = np.nan
            cfg["label_col"] = "diagnosis"
    required = [cfg["image_col"], cfg["label_col"]]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise KeyError(f"Thiếu cột {missing}; hiện có {frame.columns.tolist()}")
    for name in ["group_col", "auxiliary_col", "mask_col"]:
        if cfg.get(name) and cfg[name] not in frame.columns:
            print(f"WARNING: {name}={cfg[name]!r} không tồn tại; đặt None")
            cfg[name] = None
    cfg["metadata_cols"] = [c for c in cfg.get("metadata_cols", []) if c in frame.columns]
    return frame


def materialize_isic2024(frame, dataset_root, output_root, cfg, maximum, seed):
    import h5py
    from PIL import Image

    candidates = list(Path(dataset_root).rglob("*.hdf5")) + list(Path(dataset_root).rglob("*.h5"))
    if not candidates:
        raise FileNotFoundError("Không tìm thấy HDF5 của ISIC 2024.")
    hdf5_path = Path(cfg["hdf5_path"]) if cfg.get("hdf5_path") else max(candidates, key=lambda p: p.stat().st_size)
    if maximum and len(frame) > maximum:
        parts = []
        for _, group in frame.groupby(cfg["label_col"]):
            n = max(1, round(maximum * len(group) / len(frame)))
            parts.append(group.sample(min(n, len(group)), random_state=seed))
        frame = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    cache = Path(output_root) / "cache" / "isic2024_images"; cache.mkdir(parents=True, exist_ok=True)
    paths = []
    with h5py.File(hdf5_path, "r") as h5:
        for idx, image_id in enumerate(frame[cfg["image_col"]].astype(str)):
            target = cache / f"{image_id}.jpg"
            if not target.exists() and image_id in h5:
                with Image.open(io.BytesIO(h5[image_id][()])) as image:
                    image.convert("RGB").save(target, quality=95)
            paths.append(str(target) if target.exists() else "")
            if (idx + 1) % 5000 == 0:
                print(f"Materialized {idx + 1:,}/{len(frame):,}")
    frame[cfg["image_col"]] = paths
    return frame[frame[cfg["image_col"]] != ""].reset_index(drop=True), Path("")


def main():
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.seed is not None:
        config["seed"] = args.seed
    if args.mtl_backbone:
        config["image_encoder"] = args.mtl_backbone
    if args.mtl_variant:
        config["mtl_variant"] = args.mtl_variant
    if args.auxiliary_tasks:
        config["auxiliary_tasks"] = args.auxiliary_tasks
    active = config["active_dataset"]
    dataset_cfg = dict(config["datasets"][active])
    output_root = Path(config["output_root"]).expanduser().resolve() / safe_name(active)
    if args.experiment_name:
        output_root = output_root / safe_name(args.experiment_name)
    output_root.mkdir(parents=True, exist_ok=True)

    if config.get("download_from_kaggle"):
        reference = config.get("kaggle_reference")
        if not reference:
            raise ValueError("download_from_kaggle=true nhưng kaggle_reference rỗng")
        cache = Path(config.get("kaggle_cache_root", "~/.cache/kagglehub")).expanduser() / safe_name(active)
        dataset_root, _, _ = download_kaggle(reference, output_dir=cache)
    else:
        dataset_root = Path(dataset_cfg["dataset_root"]).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset_root: {dataset_root}")

    metadata_path = find_metadata(dataset_root, dataset_cfg)
    image_root = find_image_root(dataset_root, dataset_cfg.get("image_root"))
    frame = normalize_columns(
        load_dataset_table(dataset_root, metadata_path, active, dataset_cfg),
        active,
        dataset_cfg,
    )
    image_index = build_image_index(image_root)
    if active == "ISIC 2024" and not image_index:
        frame, image_root = materialize_isic2024(frame, dataset_root, output_root, dataset_cfg, config.get("isic2024_max_samples"), config["seed"])
    else:
        frame = normalize_images(frame, dataset_cfg["image_col"], image_index)

    print("Dataset:", active, "| rows:", len(frame), "| metadata:", dataset_cfg["metadata_cols"])
    print("Metadata path:", metadata_path, "| image root:", image_root)
    if args.dry_run:
        print("DRY RUN OK")
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng. Chạy ./setup_ubuntu.sh và python check_gpu.py")
    print("GPU:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))

    models = args.models or config["run_models"]
    summary_csv = output_root / "baseline_comparison.csv"
    summaries = pd.read_csv(summary_csv).to_dict("records") if summary_csv.exists() else []
    completed = {r["model_key"] for r in summaries if r.get("status") == "success"} if not args.force else set()

    for model_key in models:
        if model_key == "mtl":
            runtime_dataset_cfg = dict(dataset_cfg)
            runtime_dataset_cfg["image_root"] = str(image_root or "")
            variants = list(MTL_VARIANTS) if args.run_all_mtl else [
                args.mtl_variant or config.get("mtl_variant", "vanilla")
            ]
            if args.resume and len(variants) != 1:
                raise ValueError("--resume chỉ dùng khi chạy một --mtl-variant")
            for variant in variants:
                summary_key = f"mtl_{variant}"
                if summary_key in completed:
                    print("SKIP", summary_key, "(đã thành công)")
                    continue
                summaries = [r for r in summaries if r.get("model_key") != summary_key]
                run_dir = output_root / summary_key
                run_dir.mkdir(parents=True, exist_ok=True)
                try:
                    print("\n" + "=" * 90)
                    print("RUN:", MODEL_LABELS["mtl"], "| variant:", variant,
                          "| backbone:", config.get("image_encoder", "efficientnet_b0"))
                    result = run_mtl_experiment(
                        frame=frame,
                        dataset_name=active,
                        dataset_cfg=runtime_dataset_cfg,
                        config=config,
                        output_dir=run_dir,
                        variant=variant,
                        auxiliary_tasks=args.auxiliary_tasks,
                        resume=args.resume,
                    )
                    summaries.append({
                        "dataset": active,
                        "model_key": summary_key,
                        "model": f"MTL {variant}",
                        "status": "success",
                        "best_epoch": result["best_epoch"],
                        **result["metrics"],
                        "tasks": json.dumps(result["tasks"], ensure_ascii=False),
                        "output_dir": str(run_dir),
                    })
                except Exception as exc:
                    print(f"FAILED {summary_key}: {type(exc).__name__}: {exc}")
                    summaries.append({
                        "dataset": active,
                        "model_key": summary_key,
                        "model": f"MTL {variant}",
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                finally:
                    pd.DataFrame(summaries).to_csv(summary_csv, index=False, encoding="utf-8-sig")
                    pd.DataFrame(summaries).to_excel(output_root / "baseline_comparison.xlsx", index=False)
                    gc.collect()
                    torch.cuda.empty_cache()
            continue
        if model_key in completed:
            print("SKIP", model_key, "(đã thành công)"); continue
        summaries = [r for r in summaries if r.get("model_key") != model_key]
        engine_model_key = "late_fusion" if model_key == "late_fusion_matched" else model_key
        if model_key == "late_fusion_matched":
            if active != "PAD-UFES-20":
                raise ValueError("late_fusion_matched hiện chỉ được định nghĩa cho PAD-UFES-20")
            matched_fields = [
                "gender", "region", "itch", "grew", "hurt",
                "changed", "bleed", "elevation",
            ]
            missing_matched = [column for column in matched_fields if column not in frame.columns]
            if missing_matched:
                raise KeyError(f"Thiếu metadata cho late_fusion_matched: {missing_matched}")
            metadata_cols = matched_fields
            print("Matched metadata fields:", metadata_cols)
        else:
            metadata_cols = dataset_cfg["metadata_cols"] if model_key in {
                "metadata_mlp", "late_fusion", "multitask"
            } else []
        auxiliary_col = dataset_cfg.get("auxiliary_col") if engine_model_key == "multitask" else None
        mask_col = dataset_cfg.get("mask_col") if model_key == "segmentation_classification" else None
        run_dir = output_root / model_key; run_dir.mkdir(parents=True, exist_ok=True)
        try:
            training = TrainingConfig(
                dataset_name=active, image_col=dataset_cfg["image_col"], label_col=dataset_cfg["label_col"],
                image_root=str(image_root or ""), model_key=engine_model_key, metadata_cols=metadata_cols,
                group_col=dataset_cfg.get("group_col"), auxiliary_col=auxiliary_col, mask_col=mask_col,
                mask_root=dataset_cfg.get("mask_root"), image_size=config["image_size"],
                batch_size=args.batch_size or config["batch_size"], epochs=args.epochs or config["epochs"],
                learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
                validation_fraction=config["validation_fraction"], pretrained=config["pretrained"],
                class_weighted_loss=config["class_weighted_loss"], seed=config["seed"],
                num_workers=config["num_workers"], use_amp=config["use_amp"],
            )
            print("\n" + "=" * 90 + "\nRUN:", MODEL_LABELS[model_key])
            result = train_baseline(frame, training, lambda p, m: print(f"{p*100:6.2f}% | {m}"))
            save_checkpoint(result, run_dir / "best_model.pt")
            (run_dir / "report.docx").write_bytes(build_training_docx(result))
            (run_dir / "results.xlsx").write_bytes(build_training_xlsx(result))
            (run_dir / "report.pdf").write_bytes(build_training_pdf(result))
            pd.DataFrame(result["history"]).to_csv(run_dir / "history.csv", index=False)
            summaries.append({"dataset": active, "model_key": model_key, "model": MODEL_LABELS[model_key],
                              "status": "success", "best_epoch": result["best_epoch"], **result["metrics"],
                              "output_dir": str(run_dir)})
            del result
        except Exception as exc:
            print(f"FAILED {model_key}: {type(exc).__name__}: {exc}")
            summaries.append({"dataset": active, "model_key": model_key, "model": MODEL_LABELS[model_key],
                              "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            pd.DataFrame(summaries).to_csv(summary_csv, index=False, encoding="utf-8-sig")
            pd.DataFrame(summaries).to_excel(output_root / "baseline_comparison.xlsx", index=False)
            gc.collect(); torch.cuda.empty_cache()

    print(pd.DataFrame(summaries).to_string(index=False))
    archive = shutil.make_archive(str(output_root), "zip", root_dir=output_root)
    print("Kết quả:", output_root, "| ZIP:", archive)


if __name__ == "__main__":
    main()
