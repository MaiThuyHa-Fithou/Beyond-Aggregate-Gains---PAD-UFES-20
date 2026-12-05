from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


DATASET_PRESETS = {
    "PAD-UFES-20": {"task": "multiclass", "classes": 6, "group_hint": "patient_id", "image_type": "Ảnh lâm sàng"},
    "SIIM-ISIC 2020 / ISIC 2020": {"task": "binary", "classes": 2, "group_hint": "patient_id", "image_type": "Dermoscopy"},
    "HAM10000": {"task": "multiclass", "classes": 7, "group_hint": "lesion_id", "image_type": "Dermoscopy"},
    "ISIC 2019": {"task": "multiclass", "classes": 8, "group_hint": "lesion_id", "image_type": "Dermoscopy"},
    "ISIC 2024": {"task": "binary", "classes": 2, "group_hint": "patient_id", "image_type": "3D-TBP crop"},
    "Tùy chỉnh": {"task": "auto", "classes": None, "group_hint": "patient_id", "image_type": "Ảnh"},
}

MODEL_OPTIONS = {
    "Image-only CNN (ResNet-50)": "resnet50",
    "Image-only EfficientNet-B0": "efficientnet_b0",
    "Image-only Swin Transformer-T": "swin_t",
    "Metadata-only MLP": "metadata_mlp",
    "Image + metadata late fusion": "late_fusion",
    "Multi-task classification": "multitask",
    "Multi-task segmentation + classification": "segmentation_classification",
}


@dataclass
class TrainingConfig:
    dataset_name: str
    image_col: str
    label_col: str
    image_root: str
    model_key: str
    metadata_cols: list[str]
    group_col: str | None = None
    auxiliary_col: str | None = None
    mask_col: str | None = None
    mask_root: str | None = None
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    validation_fraction: float = 0.2
    pretrained: bool = True
    class_weighted_loss: bool = True
    seed: int = 42
    num_workers: int = 2
    use_amp: bool = True


class MetadataEncoder:
    """Train-only fitting for numerical standardization and categorical one-hot encoding."""
    def __init__(self):
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.scaler = StandardScaler()
        self.categories: dict[str, list[str]] = {}
        self.numeric_fill: dict[str, float] = {}

    def fit(self, frame: pd.DataFrame):
        self.numeric_cols = list(frame.select_dtypes(include=[np.number, "bool"]).columns)
        self.categorical_cols = [c for c in frame.columns if c not in self.numeric_cols]
        if self.numeric_cols:
            numeric = frame[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
            self.numeric_fill = numeric.median().fillna(0).to_dict()
            numeric = numeric.fillna(self.numeric_fill).fillna(0)
            self.scaler.fit(numeric)
        for col in self.categorical_cols:
            values = frame[col].fillna("Unknown").astype(str)
            self.categories[col] = sorted(values.unique().tolist())
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        blocks = []
        if self.numeric_cols:
            numeric = frame[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
            numeric = numeric.fillna(self.numeric_fill).fillna(0)
            blocks.append(self.scaler.transform(numeric).astype("float32"))
        for col in self.categorical_cols:
            values = frame[col].fillna("Unknown").astype(str)
            cats = self.categories[col]
            block = np.zeros((len(frame), len(cats) + 1), dtype="float32")
            mapping = {v: i for i, v in enumerate(cats)}
            for row, value in enumerate(values):
                block[row, mapping.get(value, len(cats))] = 1.0
            blocks.append(block)
        return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(frame), 0), dtype="float32")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_frame(df: pd.DataFrame, cfg: TrainingConfig):
    labels = df[cfg.label_col].astype(str)
    if cfg.group_col and cfg.group_col in df.columns:
        groups = df[cfg.group_col].fillna(df.index.to_series().astype(str)).astype(str)
        splitter = StratifiedGroupKFold(n_splits=max(2, round(1 / cfg.validation_fraction)), shuffle=True, random_state=cfg.seed)
        try:
            train_idx, val_idx = next(splitter.split(df, labels, groups))
        except ValueError:
            unique_groups = groups.drop_duplicates().index
            train_groups, val_groups = train_test_split(groups.loc[unique_groups].unique(), test_size=cfg.validation_fraction, random_state=cfg.seed)
            train_idx = np.where(groups.isin(train_groups))[0]
            val_idx = np.where(groups.isin(val_groups))[0]
    else:
        indices = np.arange(len(df))
        try:
            train_idx, val_idx = train_test_split(indices, test_size=cfg.validation_fraction, stratify=labels, random_state=cfg.seed)
        except ValueError:
            train_idx, val_idx = train_test_split(indices, test_size=cfg.validation_fraction, random_state=cfg.seed)
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def _resolve(value, root):
    path = Path(str(value))
    return path if path.is_absolute() else Path(root) / path


def build_transforms(image_size: int):
    from torchvision import transforms
    train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    valid = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train, valid


def make_dataset(frame, cfg, metadata, labels, auxiliary, transform):
    import torch
    from torch.utils.data import Dataset
    from torchvision.transforms.functional import pil_to_tensor, resize

    class SkinDataset(Dataset):
        def __len__(self): return len(frame)

        def __getitem__(self, index):
            row = frame.iloc[index]
            if cfg.model_key == "metadata_mlp":
                image = torch.zeros(3, cfg.image_size, cfg.image_size)
            else:
                image_path = _resolve(row[cfg.image_col], cfg.image_root)
                with Image.open(image_path) as source:
                    image = transform(source.convert("RGB"))
            item = {
                "image": image,
                "metadata": torch.tensor(metadata[index], dtype=torch.float32),
                "label": torch.tensor(labels[index], dtype=torch.long),
                "auxiliary": torch.tensor(auxiliary[index], dtype=torch.long),
                "auxiliary_valid": torch.tensor(auxiliary[index] >= 0, dtype=torch.bool),
            }
            if cfg.mask_col:
                mask_path = _resolve(row[cfg.mask_col], cfg.mask_root or cfg.image_root)
                if mask_path.exists():
                    with Image.open(mask_path) as mask_image:
                        mask = resize(pil_to_tensor(mask_image.convert("L")), [cfg.image_size, cfg.image_size]).float() / 255.0
                    item["mask_valid"] = torch.tensor(True)
                else:
                    mask = torch.zeros(1, cfg.image_size, cfg.image_size)
                    item["mask_valid"] = torch.tensor(False)
                item["mask"] = (mask > 0.5).float()
            return item
    return SkinDataset()


def build_model(model_key: str, num_classes: int, metadata_dim: int, auxiliary_classes: int, pretrained: bool):
    import torch
    import torch.nn as nn
    from torchvision import models

    weights = "DEFAULT" if pretrained else None

    def backbone(name):
        if name == "resnet50":
            net = models.resnet50(weights=weights); dim = net.fc.in_features; net.fc = nn.Identity()
        elif name == "efficientnet_b0":
            net = models.efficientnet_b0(weights=weights); dim = net.classifier[1].in_features; net.classifier = nn.Identity()
        elif name == "swin_t":
            net = models.swin_t(weights=weights); dim = net.head.in_features; net.head = nn.Identity()
        else:
            raise ValueError(name)
        return net, dim

    class ImageClassifier(nn.Module):
        def __init__(self, name):
            super().__init__(); self.encoder, dim = backbone(name); self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(dim, num_classes))
        def forward(self, image, metadata=None): return {"logits": self.head(self.encoder(image))}

    class MetadataMLP(nn.Module):
        def __init__(self):
            super().__init__(); self.net = nn.Sequential(nn.Linear(metadata_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))
        def forward(self, image, metadata): return {"logits": self.net(metadata)}

    class LateFusion(nn.Module):
        def __init__(self, multitask=False):
            super().__init__(); self.encoder, dim = backbone("efficientnet_b0")
            self.meta = nn.Sequential(nn.Linear(metadata_dim, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 64), nn.ReLU())
            self.shared = nn.Sequential(nn.Linear(dim + 64, 256), nn.ReLU(), nn.Dropout(.4))
            self.cls = nn.Linear(256, num_classes); self.aux = nn.Linear(256, max(auxiliary_classes, 2)) if multitask else None
        def forward(self, image, metadata):
            shared = self.shared(torch.cat([self.encoder(image), self.meta(metadata)], dim=1))
            out = {"logits": self.cls(shared)}
            if self.aux is not None: out["auxiliary_logits"] = self.aux(shared)
            return out

    class SegmentationClassification(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.resnet18(weights=weights)
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.l1, self.l2, self.l3, self.l4 = base.layer1, base.layer2, base.layer3, base.layer4
            self.cls = nn.Linear(512, num_classes)
            self.decoder = nn.Sequential(nn.ConvTranspose2d(512, 128, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(128, 32, 4, 4, 0), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 4, 0))
        def forward(self, image, metadata=None):
            x=self.stem(image); x=self.l1(x); x=self.l2(x); x=self.l3(x); feat=self.l4(x)
            logits=self.cls(feat.mean((2,3))); mask_logits=self.decoder(feat)
            if mask_logits.shape[-2:] != image.shape[-2:]: mask_logits=nn.functional.interpolate(mask_logits, image.shape[-2:], mode="bilinear", align_corners=False)
            return {"logits": logits, "mask_logits": mask_logits}

    if model_key in {"resnet50", "efficientnet_b0", "swin_t"}: return ImageClassifier(model_key)
    if model_key == "metadata_mlp": return MetadataMLP()
    if model_key == "late_fusion": return LateFusion(False)
    if model_key == "multitask": return LateFusion(True)
    if model_key == "segmentation_classification": return SegmentationClassification()
    raise ValueError(f"Mô hình không hỗ trợ: {model_key}")


def compute_metrics(y_true, probabilities, num_classes):
    pred = probabilities.argmax(axis=1)
    metrics = {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, pred)),
        "Macro F1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    try:
        if num_classes == 2:
            metrics["AUC"] = float(roc_auc_score(y_true, probabilities[:, 1]))
        else:
            metrics["Macro AUC"] = float(roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["AUC" if num_classes == 2 else "Macro AUC"] = float("nan")
    return metrics


def train_baseline(df: pd.DataFrame, cfg: TrainingConfig, progress: Callable[[float, str], None] | None = None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    progress = progress or (lambda value, text: None)
    seed_everything(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    clean = df.dropna(subset=[cfg.label_col]).reset_index(drop=True)
    if cfg.model_key != "metadata_mlp":
        clean = clean[clean[cfg.image_col].map(lambda x: _resolve(x, cfg.image_root).is_file())].reset_index(drop=True)
    if len(clean) < 4:
        label_valid = int(df[cfg.label_col].notna().sum())
        detail = f"Metadata có {len(df)} dòng; {label_valid} dòng có nhãn; chỉ {len(clean)} dòng hợp lệ sau kiểm tra ảnh."
        if cfg.model_key != "metadata_mlp":
            detail += f" Hãy kiểm tra thư mục ảnh '{cfg.image_root}' và cột ảnh '{cfg.image_col}'. Link trang Kaggle phải được tải/mount trước khi huấn luyện."
        raise ValueError(f"Cần ít nhất 4 bản ghi hợp lệ để huấn luyện. {detail}")
    train_df, val_df = split_frame(clean, cfg)
    label_encoder = LabelEncoder().fit(train_df[cfg.label_col].astype(str))
    unseen = set(val_df[cfg.label_col].astype(str)) - set(label_encoder.classes_)
    if unseen: raise ValueError(f"Validation có lớp chưa xuất hiện trong training: {sorted(unseen)}")
    y_train = label_encoder.transform(train_df[cfg.label_col].astype(str)); y_val = label_encoder.transform(val_df[cfg.label_col].astype(str))

    meta_encoder = MetadataEncoder().fit(train_df[cfg.metadata_cols]) if cfg.metadata_cols else None
    meta_train = meta_encoder.transform(train_df[cfg.metadata_cols]) if meta_encoder else np.zeros((len(train_df), 0), "float32")
    meta_val = meta_encoder.transform(val_df[cfg.metadata_cols]) if meta_encoder else np.zeros((len(val_df), 0), "float32")
    if cfg.model_key in {"metadata_mlp", "late_fusion", "multitask"} and meta_train.shape[1] == 0:
        raise ValueError("Mô hình đã chọn yêu cầu ít nhất một cột metadata.")

    aux_encoder, aux_classes = None, 0
    aux_train = np.full(len(train_df), -1); aux_val = np.full(len(val_df), -1)
    if cfg.auxiliary_col:
        aux_encoder = LabelEncoder().fit(train_df[cfg.auxiliary_col].dropna().astype(str))
        aux_classes = len(aux_encoder.classes_)
        amap = {v: i for i, v in enumerate(aux_encoder.classes_)}
        aux_train = train_df[cfg.auxiliary_col].map(lambda v: amap.get(str(v), -1) if pd.notna(v) else -1).to_numpy()
        aux_val = val_df[cfg.auxiliary_col].map(lambda v: amap.get(str(v), -1) if pd.notna(v) else -1).to_numpy()
    if cfg.model_key == "multitask" and not cfg.auxiliary_col:
        raise ValueError("Multi-task classification yêu cầu chọn cột nhãn phụ.")
    if cfg.model_key == "segmentation_classification" and not cfg.mask_col:
        raise ValueError("Segmentation + classification yêu cầu chọn cột mask.")

    tr_tf, va_tf = build_transforms(cfg.image_size)
    train_ds = make_dataset(train_df, cfg, meta_train, y_train, aux_train, tr_tf)
    val_ds = make_dataset(val_df, cfg, meta_val, y_val, aux_val, va_tf)
    workers = max(0, int(cfg.num_workers))
    loader_options = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, **loader_options)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **loader_options)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_key, len(label_encoder.classes_), meta_train.shape[1], aux_classes, cfg.pretrained).to(device)
    weights = None
    if cfg.class_weighted_loss:
        counts = np.bincount(y_train, minlength=len(label_encoder.classes_)); weights = len(y_train) / (len(counts) * np.maximum(counts, 1)); weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history, best_state, best_score = [], None, -math.inf

    for epoch in range(cfg.epochs):
        model.train(); running = 0.0
        for batch in train_loader:
            image=batch["image"].to(device, non_blocking=True); metadata=batch["metadata"].to(device, non_blocking=True); target=batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                output=model(image, metadata); loss=criterion(output["logits"], target)
                if "auxiliary_logits" in output:
                    valid=batch["auxiliary_valid"].to(device)
                    if valid.any(): loss = loss + .3 * nn.functional.cross_entropy(output["auxiliary_logits"][valid], batch["auxiliary"].to(device)[valid])
                if "mask_logits" in output:
                    valid=batch["mask_valid"].to(device)
                    if valid.any():
                        truth=batch["mask"].to(device)[valid]; pred_mask=output["mask_logits"][valid]
                        bce=nn.functional.binary_cross_entropy_with_logits(pred_mask, truth)
                        prob=torch.sigmoid(pred_mask); dice=1-(2*(prob*truth).sum()+1)/((prob+truth).sum()+1)
                        loss = loss + .5*(bce+dice)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); running += loss.item()*len(target)

        model.eval(); probs=[]; true=[]; val_loss=0.0; dices=[]
        with torch.no_grad():
            for batch in val_loader:
                image=batch["image"].to(device, non_blocking=True); metadata=batch["metadata"].to(device, non_blocking=True); target=batch["label"].to(device, non_blocking=True)
                output=model(image, metadata); val_loss += criterion(output["logits"], target).item()*len(target)
                probs.append(torch.softmax(output["logits"], 1).cpu().numpy()); true.append(target.cpu().numpy())
                if "mask_logits" in output:
                    valid=batch["mask_valid"].to(device)
                    if valid.any():
                        truth=batch["mask"].to(device)[valid]; pred=(torch.sigmoid(output["mask_logits"][valid])>.5).float()
                        dices.append(float(((2*(pred*truth).sum()+1)/((pred+truth).sum()+1)).cpu()))
        probabilities=np.concatenate(probs); y_true=np.concatenate(true); metrics=compute_metrics(y_true, probabilities, len(label_encoder.classes_))
        row={"epoch":epoch+1,"train_loss":running/len(train_ds),"val_loss":val_loss/len(val_ds),**metrics}
        if dices: row["Dice"]=float(np.mean(dices))
        history.append(row); score=metrics["Macro F1"]
        if score>best_score: best_score=score; best_state=copy.deepcopy(model.state_dict())
        progress((epoch+1)/cfg.epochs, f"Epoch {epoch+1}/{cfg.epochs} – Macro F1: {score:.4f}")

    model.load_state_dict(best_state)
    best=max(history,key=lambda x:x["Macro F1"])
    return {
        "config": asdict(cfg), "dataset_rows":len(clean), "train_rows":len(train_df), "validation_rows":len(val_df),
        "classes":label_encoder.classes_.tolist(), "device":str(device), "history":history,
        "best_epoch":best["epoch"], "metrics":{k:v for k,v in best.items() if k not in {"epoch","train_loss","val_loss"}},
        "model":model, "label_encoder":label_encoder, "metadata_encoder":meta_encoder,
    }


def save_checkpoint(result, path):
    import torch
    torch.save({"state_dict":result["model"].state_dict(),"config":result["config"],"classes":result["classes"],"metrics":result["metrics"]}, path)
