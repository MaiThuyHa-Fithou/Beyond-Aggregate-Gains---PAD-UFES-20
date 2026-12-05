"""Dataset-specific, leakage-conscious task derivation.

Call ``derive_targets`` before the existing metadata preprocessing/split code.
Missing auxiliary labels are encoded as -1 and ignored by the trainer.
"""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd


PROFILES: Dict[str, Dict] = {
    "PAD-UFES-20": {
        "diagnosis": "diagnostic", "group": "patient_id",
        "age": "age", "sex": "gender", "site": "region",
        "symptoms": ["itch", "grew", "hurt", "changed", "bleed", "elevation"],
        "malignant": {"BCC", "MEL", "SCC"},
    },
    "HAM10000": {
        "diagnosis": "dx", "group": "lesion_id",
        "age": "age", "sex": "sex", "site": "localization",
        "malignant": {"mel", "bcc", "akiec"},
    },
    "SIIM-ISIC 2020": {
        "diagnosis": "target", "group": "patient_id",
        "age": "age_approx", "sex": "sex", "site": "anatom_site_general_challenge",
    },
    "ISIC 2019": {
        "diagnosis": "diagnosis", "group": "lesion_id",
        "age": "age_approx", "sex": "sex", "site": "anatom_site_general",
        "malignant": {"MEL", "BCC", "AK", "SCC"},
    },
    "ISIC 2024": {
        "diagnosis": "target", "group": "patient_id",
        "age": "age_approx", "sex": "sex", "site": "anatom_site_general",
    },
}


def _encode(series: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    valid = series.notna()
    labels = sorted(series[valid].astype(str).unique())
    mapping = {label: index for index, label in enumerate(labels)}
    result = pd.Series(-1, index=series.index, dtype="int64")
    result.loc[valid] = series.loc[valid].astype(str).map(mapping).astype("int64")
    return result, mapping


def derive_targets(frame: pd.DataFrame, dataset_name: str,
                   requested_tasks=None) -> tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    if dataset_name not in PROFILES:
        raise KeyError(f"Dataset chưa có profile MTL: {dataset_name}")
    profile = PROFILES[dataset_name]
    requested = requested_tasks or ["diagnosis", "malignancy", "age_group", "sex", "site"]
    output, mappings = frame.copy(), {}

    diagnosis_col = profile["diagnosis"]
    if diagnosis_col not in output:
        raise KeyError(f"Thiếu cột chẩn đoán: {diagnosis_col}")
    output["task_diagnosis"], mappings["diagnosis"] = _encode(output[diagnosis_col])

    if "malignancy" in requested:
        if dataset_name in {"SIIM-ISIC 2020", "ISIC 2024"}:
            output["task_malignancy"] = pd.to_numeric(output[diagnosis_col], errors="coerce").fillna(-1).astype(int)
            mappings["malignancy"] = {"benign": 0, "malignant": 1}
        elif profile.get("malignant"):
            valid = output[diagnosis_col].notna()
            output["task_malignancy"] = -1
            output.loc[valid, "task_malignancy"] = output.loc[valid, diagnosis_col].astype(str).isin(profile["malignant"]).astype(int)
            mappings["malignancy"] = {"benign": 0, "malignant": 1}

    age_col = profile.get("age")
    if "age_group" in requested and age_col in output:
        age = pd.to_numeric(output[age_col], errors="coerce")
        output["task_age_group"] = pd.cut(age, [-np.inf, 29, 49, 69, np.inf], labels=False).fillna(-1).astype(int)
        mappings["age_group"] = {"0-29": 0, "30-49": 1, "50-69": 2, "70+": 3}

    for task in ("sex", "site"):
        column = profile.get(task)
        if task in requested and column in output:
            output[f"task_{task}"], mappings[task] = _encode(output[column])

    symptoms = [c for c in profile.get("symptoms", []) if c in output]
    if "symptoms" in requested and symptoms:
        # Multi-class count bucket, avoiding a diagnosis-derived auxiliary label.
        binary = output[symptoms].replace({"TRUE": 1, "FALSE": 0, True: 1, False: 0})
        binary = binary.apply(pd.to_numeric, errors="coerce")
        known = binary.notna().any(axis=1)
        count = binary.fillna(0).sum(axis=1).clip(upper=2).astype(int)
        output["task_symptoms"] = count.where(known, -1)
        mappings["symptoms"] = {"none": 0, "one": 1, "two_or_more": 2}
    return output, mappings


def task_classes_from_mappings(mappings: Mapping[str, Mapping]) -> Dict[str, int]:
    return {name: len(values) for name, values in mappings.items() if len(values) >= 2}
