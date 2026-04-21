"""Causal intervention tests for faithfulness validation.

1. Early answering probe — truncate input at prefix lengths, check prediction stability
2. Input reduction — iteratively remove least-important tokens until label flips
3. Rationale intervention — [MASK] rationale tokens, measure label flip rate
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.evaluation.metrics import _mask_input, _get_rationale


@dataclass
class CausalTestResults:
    """Results from causal intervention tests."""

    # Early answering
    early_answering_stability: float  # fraction of examples where truncated prefix gives same pred
    early_answering_by_length: dict[float, float]  # prefix_frac -> stability

    # Input reduction
    input_reduction_avg_steps: float  # avg steps to flip label
    input_reduction_flip_rate: float  # fraction of examples where label flipped

    # Rationale intervention
    intervention_flip_rate: float  # fraction where masking rationale flips the label
    intervention_avg_prob_drop: float  # avg probability drop when rationale is masked


@torch.no_grad()
def early_answering_probe(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    prefix_fractions: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> dict[float, float]:
    """Test whether the model needs the full input or decides early.

    For a faithful model, prediction should depend on seeing the rationale tokens.
    If prediction is stable from short prefixes, the model may use shortcuts.

    Returns:
        Dict mapping prefix_fraction -> fraction of examples with same prediction as full.
    """
    model.eval()
    results = {frac: {"same": 0, "total": 0} for frac in prefix_fractions}

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # Full prediction
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        full_preds = out["logits"].argmax(dim=-1)

        lengths = attention_mask.sum(dim=-1)

        for frac in prefix_fractions:
            # Truncate to prefix
            trunc_mask = attention_mask.clone()
            for i in range(input_ids.size(0)):
                cutoff = max(2, int(lengths[i].item() * frac))  # keep at least [CLS] + 1
                trunc_mask[i, cutoff:] = 0

            trunc_ids = input_ids * trunc_mask
            out_trunc = model(input_ids=trunc_ids, attention_mask=trunc_mask)
            trunc_preds = out_trunc["logits"].argmax(dim=-1)

            same = (trunc_preds == full_preds).sum().item()
            results[frac]["same"] += same
            results[frac]["total"] += input_ids.size(0)

    return {frac: d["same"] / max(d["total"], 1) for frac, d in results.items()}


@torch.no_grad()
def input_reduction(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_steps: int = 20,
) -> tuple[float, float]:
    """Iteratively remove least-important tokens until prediction flips.

    A faithful model with good rationales should be resilient — removing
    non-rationale tokens shouldn't flip the prediction.

    Returns:
        (avg_steps_to_flip, flip_rate)
    """
    model.eval()
    total_steps = 0
    total_flips = 0
    total_examples = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        original_preds = out["logits"].argmax(dim=-1)

        # Get importance scores (use rationale mask or gradient saliency)
        rat_mask = _get_rationale(model, input_ids, attention_mask, batch)

        for i in range(input_ids.size(0)):
            current_ids = input_ids[i:i+1].clone()
            current_attn = attention_mask[i:i+1].clone()
            orig_pred = original_preds[i].item()

            # Non-rationale, non-special tokens to remove
            removable = (~rat_mask[i]) & attention_mask[i].bool()
            removable[0] = False  # keep [CLS]
            removable = removable & (input_ids[i] != 2)  # keep [SEP]
            removable_idx = removable.nonzero(as_tuple=False).squeeze(-1)

            steps = 0
            flipped = False

            # Shuffle removable indices (remove in random order)
            perm = torch.randperm(removable_idx.size(0), device=device)
            removable_idx = removable_idx[perm]

            for step in range(min(max_steps, removable_idx.size(0))):
                idx = removable_idx[step].item()
                current_ids[0, idx] = 1  # pad
                current_attn[0, idx] = 0

                out_step = model(input_ids=current_ids, attention_mask=current_attn)
                new_pred = out_step["logits"].argmax(dim=-1).item()

                steps += 1
                if new_pred != orig_pred:
                    flipped = True
                    break

            total_steps += steps
            total_flips += int(flipped)
            total_examples += 1

    avg_steps = total_steps / max(total_examples, 1)
    flip_rate = total_flips / max(total_examples, 1)
    return avg_steps, flip_rate


@torch.no_grad()
def rationale_intervention(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Mask all rationale tokens — measure how often prediction flips.

    A faithful model should flip prediction when its rationale is removed.
    High flip rate = rationale causally controls the output = good faithfulness.

    Returns:
        (flip_rate, avg_prob_drop)
    """
    model.eval()
    flips = 0
    total_prob_drop = 0.0
    total = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # Full prediction
        out_full = model(input_ids=input_ids, attention_mask=attention_mask)
        probs_full = F.softmax(out_full["logits"], dim=-1)
        full_preds = probs_full.argmax(dim=-1)
        prob_pred_full = probs_full.gather(1, full_preds.unsqueeze(1)).squeeze(1)

        # Get rationale
        rat_mask = _get_rationale(model, input_ids, attention_mask, batch)

        # Mask rationale (keep complement only)
        complement = (~rat_mask.bool()) & attention_mask.bool()
        comp_ids, comp_attn = _mask_input(input_ids, attention_mask, complement)

        out_masked = model(input_ids=comp_ids, attention_mask=comp_attn)
        probs_masked = F.softmax(out_masked["logits"], dim=-1)
        masked_preds = probs_masked.argmax(dim=-1)
        prob_pred_masked = probs_masked.gather(1, full_preds.unsqueeze(1)).squeeze(1)

        flips += int((masked_preds != full_preds).sum().item())
        total_prob_drop += (prob_pred_full - prob_pred_masked).sum().item()
        total += input_ids.size(0)

    return flips / max(total, 1), total_prob_drop / max(total, 1)


@torch.no_grad()
def run_all_causal_tests(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> CausalTestResults:
    """Run all 3 causal intervention tests."""
    # Early answering
    ea_results = early_answering_probe(model, loader, device)
    ea_stability = sum(ea_results.values()) / len(ea_results)

    # Input reduction
    ir_steps, ir_flip_rate = input_reduction(model, loader, device)

    # Rationale intervention
    ri_flip_rate, ri_prob_drop = rationale_intervention(model, loader, device)

    return CausalTestResults(
        early_answering_stability=ea_stability,
        early_answering_by_length=ea_results,
        input_reduction_avg_steps=ir_steps,
        input_reduction_flip_rate=ir_flip_rate,
        intervention_flip_rate=ri_flip_rate,
        intervention_avg_prob_drop=ri_prob_drop,
    )
