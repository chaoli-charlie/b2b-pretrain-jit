"""LARS and the cosine schedule from the b2b probe, so the recipe transfers."""

from __future__ import annotations

import math

import torch


class LARS(torch.optim.Optimizer):
    """LARS with no trust scaling or weight decay for parameters of ndim <= 1."""

    def __init__(self, params, lr=0.0, weight_decay=0.0, momentum=0.9, trust_coefficient=0.001):
        super().__init__(
            params,
            dict(
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                trust_coefficient=trust_coefficient,
            ),
        )

    @torch.no_grad()
    def step(self) -> None:  # type: ignore[override]
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if parameter.ndim > 1:
                    grad = grad.add(parameter, alpha=group["weight_decay"])
                    param_norm = torch.norm(parameter)
                    update_norm = torch.norm(grad)
                    one = torch.ones_like(param_norm)
                    scale = torch.where(
                        param_norm > 0.0,
                        torch.where(
                            update_norm > 0.0,
                            group["trust_coefficient"] * param_norm / update_norm,
                            one,
                        ),
                        one,
                    )
                    grad = grad.mul(scale)
                state = self.state[parameter]
                if "mu" not in state:
                    state["mu"] = torch.zeros_like(parameter)
                momentum = state["mu"]
                momentum.mul_(group["momentum"]).add_(grad)
                parameter.add_(momentum, alpha=-group["lr"])


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch: float,
    base_lr: float,
    epochs: int,
    warmup_epochs: int,
    min_lr: float = 0.0,
) -> float:
    """Half-cycle cosine decay after a linear warmup."""
    if epoch < warmup_epochs:
        lr = base_lr * epoch / max(warmup_epochs, 1e-8)
    else:
        progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1e-8)
        lr = min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr
