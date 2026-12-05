"""Training loop shared by all requested MTL variants."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional

import torch
from torch import Tensor, nn

from .mtl_optimization import (GradNormWeighting, UncertaintyWeighting,
                               cagrad, pcgrad)


def masked_cross_entropy(logits: Tensor, target: Tensor,
                         class_weight: Optional[Tensor] = None) -> Optional[Tensor]:
    """Target -1 denotes a missing auxiliary label."""
    valid = target.ge(0)
    if not valid.any():
        return None
    return nn.functional.cross_entropy(logits[valid], target[valid], weight=class_weight)


def compute_task_losses(outputs: Mapping[str, Tensor], batch: Mapping,
                        class_weights: Optional[Mapping[str, Tensor]] = None) -> Dict[str, Tensor]:
    targets = batch.get("targets", {})
    losses = {}
    for name, logits in outputs.items():
        if name not in targets:
            continue
        weight = None if class_weights is None else class_weights.get(name)
        loss = masked_cross_entropy(logits, targets[name], weight)
        if loss is not None:
            losses[name] = loss
    if not losses:
        raise RuntimeError("Batch không có nhãn hợp lệ cho bất kỳ task nào")
    return losses


class MTLTrainer:
    def __init__(self, model: nn.Module, config: Mapping, device: torch.device,
                 class_weights: Optional[Mapping[str, Tensor]] = None):
        self.model, self.config, self.device = model.to(device), dict(config), device
        self.variant = self.config.get("mtl_variant", "vanilla")
        self.class_weights = {k: v.to(device) for k, v in (class_weights or {}).items()}
        task_names = list(model.tasks)
        self.balancer = None
        if self.variant == "uncertainty":
            self.balancer = UncertaintyWeighting(task_names).to(device)
        elif self.variant == "gradnorm":
            self.balancer = GradNormWeighting(task_names,
                float(self.config.get("gradnorm_alpha", 1.5))).to(device)
        parameters = list(model.parameters())
        if self.balancer is not None:
            parameters += list(self.balancer.parameters())
        self.optimizer = torch.optim.AdamW(parameters,
            lr=float(self.config.get("learning_rate", 1e-4)),
            weight_decay=float(self.config.get("weight_decay", 1e-4)))
        self.use_amp = bool(self.config.get("use_amp", True)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _move(self, batch: Mapping) -> Dict:
        return {
            "image": batch["image"].to(self.device, non_blocking=True),
            "metadata": batch["metadata"].to(self.device, non_blocking=True),
            "targets": {k: v.to(self.device, non_blocking=True)
                        for k, v in batch["targets"].items()},
        }

    def train_epoch(self, loader) -> Dict[str, float]:
        self.model.train()
        totals, batches = {}, 0
        for raw_batch in loader:
            batch = self._move(raw_batch)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(batch["image"], batch["metadata"])
                losses = compute_task_losses(outputs, batch, self.class_weights)

            if self.variant in {"pcgrad", "cagrad"}:
                # Gradient surgery uses unscaled FP32 task gradients.
                surgery_losses = [loss.float() for loss in losses.values()]
                params = [p for p in self.model.parameters() if p.requires_grad]
                if self.variant == "pcgrad":
                    pcgrad(surgery_losses, params)
                else:
                    cagrad(surgery_losses, params,
                           float(self.config.get("cagrad_alpha", 0.4)))
                self.optimizer.step()
                total = sum(surgery_losses)
            elif self.variant == "uncertainty":
                total = self.balancer(losses)
                self.scaler.scale(total).backward()
                self.scaler.step(self.optimizer); self.scaler.update()
            elif self.variant == "gradnorm":
                shared = next(p for p in self.model.shared_parameters() if p.requires_grad)
                norm_loss = self.balancer.gradnorm_loss(losses, shared)
                weight_grad = torch.autograd.grad(norm_loss, self.balancer.raw_weights,
                                                  retain_graph=True)[0]
                total = self.balancer.model_loss(losses)
                # Keep this branch unscaled: GradNorm's manually assigned task-weight
                # gradient must use the same scale as the model gradients.
                total.backward()
                self.balancer.raw_weights.grad = weight_grad
                self.optimizer.step()
            else:  # vanilla and task_attention use fixed task weights
                total = sum(self.model.tasks[name].weight * loss
                            for name, loss in losses.items())
                self.scaler.scale(total).backward()
                self.scaler.step(self.optimizer); self.scaler.update()

            batches += 1
            totals["total"] = totals.get("total", 0.0) + float(total.detach())
            for name, loss in losses.items():
                totals[name] = totals.get(name, 0.0) + float(loss.detach())
        return {name: value / max(batches, 1) for name, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, loader) -> Dict[str, float]:
        self.model.eval()
        correct, count, loss_sum, batches = {}, {}, {}, 0
        truth, probability = {}, {}
        for raw_batch in loader:
            batch = self._move(raw_batch)
            outputs = self.model(batch["image"], batch["metadata"])
            losses = compute_task_losses(outputs, batch, self.class_weights)
            batches += 1
            for name, logits in outputs.items():
                if name not in batch["targets"]:
                    continue
                target = batch["targets"][name]
                valid = target.ge(0)
                correct[name] = correct.get(name, 0) + int((logits[valid].argmax(1) == target[valid]).sum())
                count[name] = count.get(name, 0) + int(valid.sum())
                truth.setdefault(name, []).append(target[valid].cpu())
                probability.setdefault(name, []).append(torch.softmax(logits[valid], 1).cpu())
            for name, loss in losses.items():
                loss_sum[name] = loss_sum.get(name, 0.0) + float(loss)
        metrics = {f"{name}_accuracy": correct[name] / max(count[name], 1) for name in correct}
        metrics.update({f"{name}_loss": value / max(batches, 1) for name, value in loss_sum.items()})
        try:
            from sklearn.metrics import (average_precision_score,
                                         balanced_accuracy_score, confusion_matrix,
                                         f1_score, roc_auc_score)
            for name in truth:
                y_true = torch.cat(truth[name]).numpy()
                y_prob = torch.cat(probability[name]).numpy()
                y_pred = y_prob.argmax(1)
                labels = list(range(y_prob.shape[1]))
                matrix = confusion_matrix(y_true, y_pred, labels=labels)
                tp = matrix.diagonal()
                fn = matrix.sum(1) - tp
                fp = matrix.sum(0) - tp
                tn = matrix.sum() - tp - fn - fp
                metrics[f"{name}_balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
                metrics[f"{name}_macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                metrics[f"{name}_sensitivity"] = float((tp / (tp + fn).clip(1, None)).mean())
                metrics[f"{name}_specificity"] = float((tn / (tn + fp).clip(1, None)).mean())
                try:
                    if y_prob.shape[1] == 2:
                        metrics[f"{name}_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
                        metrics[f"{name}_pr_auc"] = float(
                            average_precision_score(y_true, y_prob[:, 1]))
                        metrics[f"{name}_positive_sensitivity"] = float(
                            matrix[1, 1] / max(matrix[1, :].sum(), 1))
                        metrics[f"{name}_positive_specificity"] = float(
                            matrix[0, 0] / max(matrix[0, :].sum(), 1))
                    else:
                        metrics[f"{name}_auc"] = float(roc_auc_score(
                            y_true, y_prob, labels=labels, multi_class="ovr", average="macro"))
                except ValueError:
                    metrics[f"{name}_auc"] = float("nan")
        except ImportError:
            pass
        return metrics

    def save_checkpoint(self, path: Path, epoch: int, best_metric: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": epoch, "best_metric": best_metric,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "balancer": None if self.balancer is None else self.balancer.state_dict(),
                    "config": self.config}, path)

    def load_checkpoint(self, path: Path) -> tuple[int, float]:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.balancer is not None and state.get("balancer"):
            self.balancer.load_state_dict(state["balancer"])
        return int(state["epoch"]) + 1, float(state.get("best_metric", -1.0))


def run_training(model, train_loader, val_loader, config: Mapping,
                 output_dir: str | Path, class_weights=None, resume: str | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = MTLTrainer(model, config, device, class_weights)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, best = (0, -1.0)
    if resume:
        start_epoch, best = trainer.load_checkpoint(Path(resume))
    history = []
    main_task = config.get("main_task", "diagnosis")
    for epoch in range(start_epoch, int(config.get("epochs", 30))):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        row = {"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics}
        history.append(row)
        score = val_metrics.get(f"{main_task}_balanced_accuracy",
                                val_metrics.get(f"{main_task}_accuracy", -1.0))
        trainer.save_checkpoint(output_dir / "last.pth", epoch, best)
        if score > best:
            best = score
            trainer.save_checkpoint(output_dir / "best.pth", epoch, best)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return history
