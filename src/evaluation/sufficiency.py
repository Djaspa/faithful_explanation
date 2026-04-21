"""ERASER sufficiency metric — quick version for pilot sweep.

Sufficiency = avg(prob_full - prob_rationale_only) for the predicted class.
Lower is better (rationale alone is sufficient).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def compute_sufficiency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute average sufficiency score over a dataset.

    For models with get_rationale(), uses the model's own rationale.
    For models without, uses gold rationale_mask from the batch.

    Sufficiency = mean(P(y|x) - P(y|rationale_only))
    Lower = more sufficient = better.
    """
    model.eval()
    total_suff = 0.0
    count = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # Full prediction
        out_full = model(input_ids=input_ids, attention_mask=attention_mask)
        probs_full = F.softmax(out_full["logits"], dim=-1)
        preds = probs_full.argmax(dim=-1)
        prob_pred_full = probs_full.gather(1, preds.unsqueeze(1)).squeeze(1)

        # Get rationale mask
        if hasattr(model, "get_rationale"):
            rat_mask = model.get_rationale(input_ids, attention_mask)  # type: ignore[operator]
        else:
            rat_mask = batch["rationale_mask"]

        # Mask to rationale-only
        special = torch.zeros_like(input_ids, dtype=torch.bool)
        special[:, 0] = True
        special = special | (input_ids == 2)
        keep = rat_mask | special

        masked_ids = input_ids.clone()
        masked_ids[~keep] = 1  # pad token
        masked_attn = attention_mask.clone()
        masked_attn[~keep] = 0

        # Rationale-only prediction
        out_rat = model(input_ids=masked_ids, attention_mask=masked_attn)
        probs_rat = F.softmax(out_rat["logits"], dim=-1)
        prob_pred_rat = probs_rat.gather(1, preds.unsqueeze(1)).squeeze(1)

        # Sufficiency = P(y|x) - P(y|rationale)
        suff = (prob_pred_full - prob_pred_rat).sum().item()
        total_suff += suff
        count += input_ids.size(0)

    return total_suff / max(count, 1)
