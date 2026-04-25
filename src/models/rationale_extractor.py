"""Differentiable token-level rationale extractor with Gumbel-Softmax."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GumbelRationaleExtractor(nn.Module):
    """Per-token binary rationale selection via Gumbel-Softmax straight-through.

    Produces a differentiable binary mask z ∈ {0,1}^T during forward pass
    (hard in the forward direction, soft gradients backward).

    Args:
        hidden_size: Encoder hidden dimension.
        init_temperature: Starting Gumbel-Softmax temperature.
        min_temperature: Minimum temperature (annealing floor).
        dropout: Dropout on the projection head.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        init_temperature: float = 1.0,
        min_temperature: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),  # 2 classes: keep / discard
        )
        self.temperature = init_temperature
        self.min_temperature = min_temperature

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Produce a binary rationale mask.

        Args:
            hidden_states: (batch, seq_len, hidden_size) from the encoder.
            attention_mask: (batch, seq_len) — 1 for real tokens, 0 for padding.

        Returns:
            z: (batch, seq_len) binary mask — 1 = keep, 0 = discard.
                Differentiable via straight-through estimator.
        """
        logits = self.projector(hidden_states)  # (batch, seq_len, 2)

        if self.training:
            # Gumbel-Softmax with straight-through
            soft = F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)
            z = soft[:, :, 1]  # probability of "keep" class
        else:
            # At eval, just take argmax
            z = logits.argmax(dim=-1).float()

        # Zero out padding positions
        z = z * attention_mask.float()
        return z

    def anneal_temperature(self, factor: float = 0.95) -> float:
        """Reduce temperature by multiplicative factor. Returns new temperature."""
        self.temperature = max(self.min_temperature, self.temperature * factor)
        return self.temperature

    def get_keep_probs(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return soft keep probabilities (for analysis, not training)."""
        logits = self.projector(hidden_states)
        return F.softmax(logits, dim=-1)[:, :, 1]
