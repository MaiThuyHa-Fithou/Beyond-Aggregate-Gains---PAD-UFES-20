from __future__ import annotations

import io
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class SurveyConfig:
    dataset_name: str
    label_col: str
    image_col: str | None = None
    patient_col: str | None = None
    mask_col: str | None = None
    image_root: str | None = None
    mask_root: str | None = None
    max_images_to_check: int = 1000


@dataclass
class ImageAudit:
    referenced: int = 0
    found: int = 0
    missing: int = 0
    corrupt: int = 0
    checked: int = 0
    masks_found: int = 0
    widths_mean: float | None = None
    heights_mean: float | None = None


def read_metadata(file_or_path) -> pd.DataFrame:
    """Read CSV/TSV/XLSX with practical encoding fallbacks."""
    name = getattr(file_or_path, "name", str(file_or_path)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_or_path)
    if name.endswith(".tsv"):
        return pd.read_csv(file_or_path, sep="\t")
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            return pd.read_csv(file_or_path, encoding=encoding, sep=None, engine="python")
        except UnicodeDecodeError:
            continue
    raise ValueError("Không thể đọc metadata. Hãy kiểm tra mã hóa và dấu phân cách của tệp.")


def resolve_file(value, root: str | None, extensions: Iterable[str] = IMAGE_EXTENSIONS) -> Path | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    raw = Path(str(value).strip())
    candidates = [raw]
    if root:
        candidates.insert(0, Path(root) / raw)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
        if candidate.suffix == "":
            for ext in extensions:
                with_ext = candidate.with_suffix(ext)
                if with_ext.is_file():
                    return with_ext
    return None


def audit_images(df: pd.DataFrame, cfg: SurveyConfig) -> tuple[ImageAudit, pd.DataFrame]:
    audit = ImageAudit()
    rows = []
    if not cfg.image_col or cfg.image_col not in df.columns:
        return audit, pd.DataFrame()

    audit.referenced = int(df[cfg.image_col].notna().sum())
    sample = df[df[cfg.image_col].notna()].head(cfg.max_images_to_check)
    widths, heights = [], []
    for idx, row in sample.iterrows():
        path = resolve_file(row[cfg.image_col], cfg.image_root)
        status, width, height = "Thiếu", None, None
        if path:
            audit.found += 1
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
                widths.append(width)
                heights.append(height)
                status = "Hợp lệ"
            except Exception:
                audit.corrupt += 1
                status = "Lỗi ảnh"
        else:
            audit.missing += 1

        mask_path = None
        if cfg.mask_col and cfg.mask_col in df.columns:
            mask_path = resolve_file(row[cfg.mask_col], cfg.mask_root or cfg.image_root)
        if mask_path:
            audit.masks_found += 1
        rows.append({
            "row_index": idx,
            "image_value": row[cfg.image_col],
            "resolved_path": str(path) if path else "",
            "status": status,
            "width": width,
            "height": height,
            "mask_found": bool(mask_path),
        })

    audit.checked = len(sample)
    audit.widths_mean = round(float(np.mean(widths)), 1) if widths else None
    audit.heights_mean = round(float(np.mean(heights)), 1) if heights else None
    return audit, pd.DataFrame(rows)


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        examples = ", ".join(map(str, non_null.astype(str).unique()[:3]))
        records.append({
            "Cột": col,
            "Kiểu dữ liệu": str(series.dtype),
            "Thiếu (n)": int(series.isna().sum()),
            "Thiếu (%)": round(float(series.isna().mean() * 100), 2),
            "Số giá trị duy nhất": int(series.nunique(dropna=True)),
            "Ví dụ": examples,
        })
    return pd.DataFrame(records)


def patient_leakage_summary(df: pd.DataFrame, patient_col: str | None) -> dict:
    if not patient_col or patient_col not in df.columns:
        return {"available": False}
    counts = df.groupby(patient_col, dropna=True).size()
    return {
        "available": True,
        "patients": int(counts.size),
        "images_per_patient_mean": round(float(counts.mean()), 2) if len(counts) else 0,
        "images_per_patient_max": int(counts.max()) if len(counts) else 0,
        "duplicate_patient_rows": int((counts - 1).clip(lower=0).sum()),
        "recommendation": "Chia train/validation/test theo patient_id, không chia ngẫu nhiên theo ảnh.",
    }


def baseline_table(has_images: bool, has_metadata: bool, has_masks: bool) -> pd.DataFrame:
    rows = [
        [1, "Image-only", "Ảnh tổn thương da", "Nhãn phân loại", "Baseline ảnh", "Accuracy, F1, AUC"],
        [2, "Metadata-only", "Metadata lâm sàng", "Nhãn phân loại", "Đánh giá vai trò metadata", "Accuracy, F1, AUC"],
        [3, "Image + metadata", "Ảnh + metadata", "Nhãn phân loại", "Baseline hợp nhất", "Accuracy, F1, AUC"],
        [4, "Multi-task", "Ảnh + metadata", "Nhiều đầu ra", "Baseline học đa nhiệm", "AUC, Dice/IoU nếu có mask"],
    ]
    table = pd.DataFrame(rows, columns=["STT", "Nhóm mô hình", "Đầu vào", "Đầu ra", "Vai trò", "Chỉ số đánh giá"])
    applicability = [has_images, has_metadata, has_images and has_metadata, has_images and (has_metadata or has_masks)]
    table["Khả thi"] = ["Có" if item else "Chưa đủ dữ liệu" for item in applicability]
    return table


def survey_dataset(df: pd.DataFrame, cfg: SurveyConfig) -> dict:
    if cfg.label_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn '{cfg.label_col}'.")
    label_counts = df[cfg.label_col].fillna("<Thiếu nhãn>").astype(str).value_counts().rename_axis("Nhãn").reset_index(name="Số lượng")
    label_counts["Tỷ lệ (%)"] = (label_counts["Số lượng"] / max(len(df), 1) * 100).round(2)
    profile = column_profile(df)
    audit, audit_rows = audit_images(df, cfg)
    patient = patient_leakage_summary(df, cfg.patient_col)
    metadata_cols = [c for c in df.columns if c not in {cfg.label_col, cfg.image_col, cfg.mask_col, cfg.patient_col}]
    has_images = bool(cfg.image_col)
    has_masks = bool(cfg.mask_col and cfg.mask_col in df.columns and audit.masks_found > 0)
    result = {
        "config": asdict(cfg),
        "overview": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "classes": int(df[cfg.label_col].nunique(dropna=True)),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_rate": round(float(df.isna().mean().mean() * 100), 2),
            "metadata_columns": len(metadata_cols),
        },
        "label_counts": label_counts,
        "column_profile": profile,
        "image_audit": asdict(audit),
        "image_audit_rows": audit_rows,
        "patient_summary": patient,
        "baseline": baseline_table(has_images, bool(metadata_cols), has_masks),
        "warnings": [],
    }
    if df[cfg.label_col].isna().any():
        result["warnings"].append("Có bản ghi thiếu nhãn phân loại.")
    if len(label_counts) > 1 and label_counts["Số lượng"].min() > 0:
        ratio = label_counts["Số lượng"].max() / label_counts["Số lượng"].min()
        if ratio >= 3:
            result["warnings"].append(f"Mất cân bằng lớp đáng chú ý (tỷ lệ lớp lớn/nhỏ = {ratio:.1f}).")
    if audit.missing:
        result["warnings"].append(f"Không tìm thấy {audit.missing}/{audit.checked} ảnh đã kiểm tra.")
    if audit.corrupt:
        result["warnings"].append(f"Có {audit.corrupt} ảnh lỗi trong mẫu kiểm tra.")
    if not patient.get("available"):
        result["warnings"].append("Chưa chọn cột bệnh nhân; chưa thể kiểm tra yêu cầu chia dữ liệu theo bệnh nhân.")
    return result

