"""Pooling and classifier heads for the downstream probe.

These are the b2b probe's heads (gated attention MIL pooling from Ilse et al.
2018, a BatchNorm without affine parameters to whiten frozen features, then a
linear or 2-layer MLP classifier), rewritten to run on a padded batch with a
mask rather than a Python loop over subjects.  Nights differ in length, so the
loop is the obvious implementation; it is also thousands of tiny kernel
launches per step, which dominates the cost of a 32-label sweep.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def pad_bags(bags: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """``[(T_i, D)] -> ((B, T_max, D), (B, T_max) bool mask)``."""
    lengths = [bag.shape[0] for bag in bags]
    width = max(lengths)
    dim = bags[0].shape[-1]
    out = bags[0].new_zeros((len(bags), width, dim))
    mask = torch.zeros((len(bags), width), dtype=torch.bool, device=bags[0].device)
    for index, bag in enumerate(bags):
        out[index, : bag.shape[0]] = bag
        mask[index, : bag.shape[0]] = True
    return out, mask


class MILAttentionGating(nn.Module):
    """Gated attention MIL pooling over a masked token set. ``(B, T, D) -> (B, D)``."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.V = nn.Linear(embed_dim, hidden_dim)
        self.U = nn.Linear(embed_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.w(torch.tanh(self.V(tokens)) * torch.sigmoid(self.U(tokens)))
        logits = logits.squeeze(-1)
        if mask is not None:
            # Padding must not draw attention mass, and must not contribute a
            # finite value after the softmax either.
            logits = logits.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        return torch.einsum("bt,btd->bd", weights, tokens)


class ProbeHead(nn.Module):
    """MIL pooling over a night's tokens, then a whitened classifier."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int = 2,
        mlp_head: bool = True,
        dropout: float = 0.4,
        demo_dim: int = 0,
    ) -> None:
        super().__init__()
        self.pool = MILAttentionGating(embed_dim)
        # Demographics are concatenated AFTER MIL pooling: they are per-subject,
        # not per-token, so they must not take part in the attention over
        # tokens. With demo_dim=0 this is bit-identical to the head without
        # fusion, so earlier results stay reproducible.
        self.demo_dim = demo_dim
        in_dim = embed_dim + demo_dim
        if mlp_head:
            hidden = in_dim // 2
            self.classifier = nn.Sequential(
                nn.BatchNorm1d(in_dim, affine=False, eps=1e-6),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.BatchNorm1d(in_dim, affine=False, eps=1e-6),
                nn.Linear(in_dim, num_classes),
            )
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        tokens: torch.Tensor | list[torch.Tensor],
        mask: torch.Tensor | None = None,
        demo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Accepts a padded ``(B, T, D)`` batch with a mask, or a list of bags.

        ``demo`` is an optional ``(B, demo_dim)`` per-subject covariate block.
        """
        if isinstance(tokens, list):
            tokens, mask = pad_bags(tokens)
        pooled = self.pool(tokens, mask)
        if self.demo_dim:
            if demo is None:
                raise ValueError(
                    f"head was built with demo_dim={self.demo_dim} but no "
                    "demographics were passed"
                )
            pooled = torch.cat([pooled, demo.to(dtype=pooled.dtype)], dim=-1)
        elif demo is not None:
            raise ValueError("demographics passed to a head built without them")
        return self.classifier(pooled)


class EMAModel:
    """Exponential moving average of the trainable head parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    parameter.detach(), alpha=1.0 - self.decay
                )

    def swap_in(self, model: nn.Module) -> dict[str, torch.Tensor]:
        original = {}
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                original[name] = parameter.detach().clone()
                parameter.data.copy_(self.shadow[name])
        return original

    def swap_out(self, model: nn.Module, original: dict[str, torch.Tensor]) -> None:
        for name, parameter in model.named_parameters():
            if name in original:
                parameter.data.copy_(original[name])
