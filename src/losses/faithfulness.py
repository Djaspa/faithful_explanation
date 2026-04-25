"""Faithfulness loss terms for the novel training objective.

L = L_pred(full) + λ_s·L_suff + λ_c·L_comp + λ_r·L_sparsity + λ_k·L_contiguity
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sufficiency_loss(
    logits_rationale: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """L_suff: rationale-only view must predict the correct label.

    Low sufficiency loss means the rationale alone is sufficient for prediction.
    This is cross-entropy on the rationale-only masked input.
    """
    return F.cross_entropy(logits_rationale, labels)


def comprehensiveness_loss(
    logits_complement: torch.Tensor,
    num_labels: int,
) -> torch.Tensor:
    """L_comp: complement-only view should NOT predict well (push toward uniform).

    High comprehensiveness means removing the rationale destroys prediction.
    We push the complement logits toward a uniform distribution via KL divergence.
    """
    uniform = torch.full_like(logits_complement, 1.0 / num_labels)
    log_probs = F.log_softmax(logits_complement, dim=-1)
    # KL(uniform || model) — want model to match uniform
    kl = F.kl_div(log_probs, uniform, reduction="batchmean")
    return kl


def sparsity_loss(
    z: torch.Tensor,
    attention_mask: torch.Tensor,
    target_ratio: float = 0.2,
) -> torch.Tensor:
    """L_sparsity: encourage rationale mask to select ~target_ratio of tokens.

    Squared difference between actual selection ratio and target.
    """
    # Per-example rationale ratio
    lengths = attention_mask.float().sum(dim=-1)  # (batch,)
    selected = (z * attention_mask.float()).sum(dim=-1)  # (batch,)
    ratios = selected / lengths.clamp(min=1)

    return ((ratios - target_ratio) ** 2).mean()


def contiguity_loss(
    z: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """L_contiguity: penalize fragmented rationale selections.

    Counts transitions (0→1 or 1→0) in the mask, encouraging contiguous spans.
    """
    # Differences between adjacent positions
    transitions = torch.abs(z[:, 1:] - z[:, :-1])  # (batch, seq_len-1)
    # Mask out transitions involving padding
    mask = attention_mask[:, 1:].float() * attention_mask[:, :-1].float()
    masked_transitions = transitions * mask

    # Average transitions per example, normalized by sequence length
    lengths = mask.sum(dim=-1).clamp(min=1)
    return (masked_transitions.sum(dim=-1) / lengths).mean()
