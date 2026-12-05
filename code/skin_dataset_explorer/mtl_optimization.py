"""Dynamic task weighting and gradient-conflict control for MTL."""
from __future__ import annotations

import random
from typing import Dict, Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn


class UncertaintyWeighting(nn.Module):
    """Kendall-style homoscedastic uncertainty weighting."""
    def __init__(self, task_names: Sequence[str]):
        super().__init__()
        self.task_names = list(task_names)
        self.log_vars = nn.Parameter(torch.zeros(len(task_names)))

    def forward(self, losses: Mapping[str, Tensor]) -> Tensor:
        total = next(iter(losses.values())).new_zeros(())
        for index, name in enumerate(self.task_names):
            if name in losses:
                precision = torch.exp(-self.log_vars[index])
                total = total + precision * losses[name] + self.log_vars[index]
        return total

    def current_weights(self) -> Dict[str, float]:
        values = torch.exp(-self.log_vars.detach()).cpu().tolist()
        return dict(zip(self.task_names, values))


class GradNormWeighting(nn.Module):
    """GradNorm task weights; update_weights must run before model backward."""
    def __init__(self, task_names: Sequence[str], alpha: float = 1.5):
        super().__init__()
        self.task_names = list(task_names)
        self.raw_weights = nn.Parameter(torch.zeros(len(task_names)))
        self.alpha = alpha
        self._initial: Dict[str, Tensor] = {}

    def positive_weights(self) -> Tensor:
        w = torch.nn.functional.softplus(self.raw_weights) + 1e-6
        return len(self.task_names) * w / w.sum()

    def model_loss(self, losses: Mapping[str, Tensor]) -> Tensor:
        weights = self.positive_weights().detach()
        return sum(weights[i] * losses[name] for i, name in enumerate(self.task_names)
                   if name in losses)

    def gradnorm_loss(self, losses: Mapping[str, Tensor], shared_parameter: Tensor) -> Tensor:
        weights = self.positive_weights()
        valid = [(i, n) for i, n in enumerate(self.task_names) if n in losses]
        for _, name in valid:
            self._initial.setdefault(name, losses[name].detach().clamp_min(1e-8))
        norms, rates = [], []
        for i, name in valid:
            grad = torch.autograd.grad(losses[name], shared_parameter,
                                       retain_graph=True, create_graph=False,
                                       allow_unused=True)[0]
            base_norm = shared_parameter.new_zeros(()) if grad is None else grad.detach().norm()
            norms.append(weights[i] * base_norm)
            rates.append((losses[name].detach() / self._initial[name]).clamp_min(1e-8))
        norms_t = torch.stack(norms)
        rates_t = torch.stack(rates)
        inverse_rate = rates_t / rates_t.mean()
        target = norms_t.detach().mean() * inverse_rate.pow(self.alpha)
        return torch.abs(norms_t - target).sum()

    def current_weights(self) -> Dict[str, float]:
        return dict(zip(self.task_names, self.positive_weights().detach().cpu().tolist()))


def _flat_grad(loss: Tensor, parameters: Sequence[nn.Parameter], retain_graph: bool) -> Tensor:
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph,
                                allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(parameters, grads)])


def _set_flat_grad(parameters: Sequence[nn.Parameter], flat: Tensor) -> None:
    offset = 0
    for parameter in parameters:
        size = parameter.numel()
        parameter.grad = flat[offset:offset + size].view_as(parameter).clone()
        offset += size


def pcgrad(losses: Iterable[Tensor], parameters: Sequence[nn.Parameter]) -> None:
    """Project conflicting task gradients, then write their mean to .grad."""
    losses = list(losses)
    grads = [_flat_grad(loss, parameters, i < len(losses) - 1)
             for i, loss in enumerate(losses)]
    projected = []
    for grad in grads:
        adjusted = grad.clone()
        others = grads.copy()
        random.shuffle(others)
        for other in others:
            dot = torch.dot(adjusted, other)
            if dot < 0:
                adjusted -= dot * other / other.square().sum().clamp_min(1e-12)
        projected.append(adjusted)
    _set_flat_grad(parameters, torch.stack(projected).mean(0))


def cagrad(losses: Iterable[Tensor], parameters: Sequence[nn.Parameter],
           conflict_aversion: float = 0.4, iterations: int = 20) -> None:
    """CAGrad with a differentiable projected-simplex inner solver.

    This avoids a SciPy dependency and works entirely on the current device.
    """
    losses = list(losses)
    grads = [_flat_grad(loss, parameters, i < len(losses) - 1)
             for i, loss in enumerate(losses)]
    matrix = torch.stack(grads)                 # [tasks, parameters]
    gram = matrix @ matrix.t()
    task_count = len(grads)
    mean_grad = matrix.mean(0)
    scale = conflict_aversion * mean_grad.norm().detach()
    logits = torch.zeros(task_count, device=matrix.device, requires_grad=True)
    for _ in range(iterations):
        weights = torch.softmax(logits, dim=0)
        weighted = weights @ matrix
        objective = torch.dot(weighted, mean_grad) + scale * weighted.norm()
        derivative = torch.autograd.grad(objective, logits)[0]
        logits = (logits - 0.1 * derivative).detach().requires_grad_(True)
    weights = torch.softmax(logits.detach(), dim=0)
    weighted = weights @ matrix
    coefficient = scale / weighted.norm().clamp_min(1e-12)
    combined = mean_grad + coefficient * weighted
    combined /= (1.0 + conflict_aversion ** 2)
    _set_flat_grad(parameters, combined)
