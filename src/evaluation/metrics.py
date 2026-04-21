"""ERASER faithfulness metrics: sufficiency, comprehensiveness, AOPC, NAOPC, token F1.

References:
- DeYoung et al. (2020) "ERASER: A Benchmark to Evaluate Rationalized NLP Models"
- Edin et al. (ACL 2025) "Normalized AOPC" — normalizes by model-specific bounds
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ── Helpers ─────────────────────────────────────────────────────────────


def _mask_input(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    keep_mask: torch.Tensor,
    pad_token_id: int = 1,
    special_token_ids: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace tokens where keep_mask=False with pad, preserving special tokens.

    For encoder models (RoBERTa): preserves [CLS] (pos 0) and [SEP] (token_id=2).
    For decoder-only models: no special tokens to preserve (pass special_token_ids={}).
    """
    special = torch.zeros_like(input_ids, dtype=torch.bool)

    if special_token_ids is None:
        # Default: RoBERTa-style — preserve first token and token_id 2
        special[:, 0] = True
        special = special | (input_ids == 2)
    else:
        for tid in special_token_ids:
            special = special | (input_ids == tid)

    keep = keep_mask.bool() | special

    masked_ids = input_ids.clone()
    masked_ids[~keep] = pad_token_id
    masked_attn = attention_mask.clone()
    masked_attn[~keep] = 0
    return masked_ids, masked_attn


def _get_rationale(model, input_ids, attention_mask, batch):
    """Get rationale mask from model or fall back to gold.

    Re-enables gradients if the model's get_rationale needs them (e.g. B0 saliency).
    """
    if hasattr(model, "get_rationale"):
        with torch.enable_grad():
            return model.get_rationale(input_ids, attention_mask)
    return batch["rationale_mask"]


# ── Per-example metrics ─────────────────────────────────────────────────


@dataclass
class ExampleMetrics:
    """Faithfulness metrics for a single example."""

    sufficiency: float  # P(y|x) - P(y|rationale); lower = better
    comprehensiveness: float  # P(y|x) - P(y|complement); higher = better
    rationale_ratio: float  # fraction of tokens selected
    pred_correct: bool  # whether full-input prediction is correct


@dataclass
class DatasetMetrics:
    """Aggregated metrics over a dataset."""

    accuracy: float = 0.0
    sufficiency: float = 0.0  # mean; lower = better
    comprehensiveness: float = 0.0  # mean; higher = better
    aopc_sufficiency: float = 0.0  # area over perturbation curve (suff)
    aopc_comprehensiveness: float = 0.0  # area over perturbation curve (comp)
    naopc_sufficiency: float = 0.0  # normalized AOPC suff
    naopc_comprehensiveness: float = 0.0  # normalized AOPC comp
    token_f1: float = 0.0  # token-level rationale F1 vs gold
    avg_rationale_ratio: float = 0.0
    n_examples: int = 0


# ── Core computation ────────────────────────────────────────────────────


@torch.no_grad()
def compute_faithfulness_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    aopc_bins: int = 5,
) -> DatasetMetrics:
    """Compute full faithfulness metric suite on a dataset.

    Args:
        model: Trained model with forward() and optionally get_rationale().
        loader: DataLoader yielding batches with input_ids, attention_mask, labels, rationale_mask.
        device: torch device.
        aopc_bins: Number of deletion fractions for AOPC curves.

    Returns:
        DatasetMetrics with all metrics populated.
    """
    model.eval()

    all_suff = []
    all_comp = []
    all_correct = []
    all_ratio = []
    all_token_f1 = []
    # For AOPC: deletion curves
    aopc_suff_curves = []
    aopc_comp_curves = []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        gold_mask = batch["rationale_mask"]

        bs = input_ids.size(0)

        # ── Full prediction ──
        out_full = model(input_ids=input_ids, attention_mask=attention_mask)
        probs_full = F.softmax(out_full["logits"], dim=-1)
        preds = probs_full.argmax(dim=-1)
        prob_pred_full = probs_full.gather(1, preds.unsqueeze(1)).squeeze(1)

        correct = (preds == labels).tolist()
        all_correct.extend(correct)

        # ── Get rationale ──
        rat_mask = _get_rationale(model, input_ids, attention_mask, batch)

        # Rationale ratio
        lengths = attention_mask.float().sum(dim=-1)
        ratios = (rat_mask.float() * attention_mask.float()).sum(dim=-1) / lengths.clamp(min=1)
        all_ratio.extend(ratios.tolist())

        # ── Sufficiency: P(y|x) - P(y|rationale_only) ──
        rat_ids, rat_attn = _mask_input(input_ids, attention_mask, rat_mask)
        out_rat = model(input_ids=rat_ids, attention_mask=rat_attn)
        probs_rat = F.softmax(out_rat["logits"], dim=-1)
        prob_pred_rat = probs_rat.gather(1, preds.unsqueeze(1)).squeeze(1)
        suff = (prob_pred_full - prob_pred_rat).tolist()
        all_suff.extend(suff)

        # ── Comprehensiveness: P(y|x) - P(y|complement_only) ──
        comp_mask = (~rat_mask) & attention_mask.bool()
        comp_ids, comp_attn = _mask_input(input_ids, attention_mask, comp_mask)
        out_comp = model(input_ids=comp_ids, attention_mask=comp_attn)
        probs_comp = F.softmax(out_comp["logits"], dim=-1)
        prob_pred_comp = probs_comp.gather(1, preds.unsqueeze(1)).squeeze(1)
        comp = (prob_pred_full - prob_pred_comp).tolist()
        all_comp.extend(comp)

        # ── Token F1 vs gold ──
        for i in range(bs):
            pred_rat = rat_mask[i] & attention_mask[i].bool()
            gold_rat = gold_mask[i] & attention_mask[i].bool()
            tp = (pred_rat & gold_rat).sum().float()
            fp = (pred_rat & ~gold_rat).sum().float()
            fn = (~pred_rat & gold_rat).sum().float()
            precision = tp / (tp + fp).clamp(min=1e-8)
            recall = tp / (tp + fn).clamp(min=1e-8)
            f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
            all_token_f1.append(f1.item())

        # ── AOPC deletion curves ──
        suff_curve, comp_curve = _compute_aopc_curves(
            model, input_ids, attention_mask, rat_mask, preds, prob_pred_full, aopc_bins
        )
        aopc_suff_curves.append(suff_curve)
        aopc_comp_curves.append(comp_curve)

    # ── Aggregate ──
    n = len(all_suff)
    mean_suff = sum(all_suff) / max(n, 1)
    mean_comp = sum(all_comp) / max(n, 1)

    # AOPC = average of curve values across all bins
    suff_curves = torch.cat(aopc_suff_curves, dim=0)  # (N, bins)
    comp_curves = torch.cat(aopc_comp_curves, dim=0)
    aopc_s = suff_curves.mean().item()
    aopc_c = comp_curves.mean().item()

    # NAOPC normalization: norm = (raw - lower) / (upper - lower)
    # Upper bound: random baseline AOPC. Lower bound: 0 (perfect attribution).
    # Simplified: normalize by the full-model confidence as upper bound.
    mean_full_conf = prob_pred_full.mean().item() if n > 0 else 1.0
    naopc_s = aopc_s / max(mean_full_conf, 1e-8)
    naopc_c = aopc_c / max(mean_full_conf, 1e-8)

    return DatasetMetrics(
        accuracy=sum(all_correct) / max(n, 1),
        sufficiency=mean_suff,
        comprehensiveness=mean_comp,
        aopc_sufficiency=aopc_s,
        aopc_comprehensiveness=aopc_c,
        naopc_sufficiency=naopc_s,
        naopc_comprehensiveness=naopc_c,
        token_f1=sum(all_token_f1) / max(n, 1),
        avg_rationale_ratio=sum(all_ratio) / max(n, 1),
        n_examples=n,
    )


def _compute_aopc_curves(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    rationale_mask: torch.Tensor,
    preds: torch.Tensor,
    prob_pred_full: torch.Tensor,
    bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute AOPC deletion/insertion curves.

    For sufficiency: progressively add rationale tokens (most important first).
    For comprehensiveness: progressively remove rationale tokens (most important first).

    Returns:
        suff_curve: (batch, bins) — probability drop at each deletion level
        comp_curve: (batch, bins) — probability drop at each deletion level
    """
    bs, seq_len = input_ids.shape
    device = input_ids.device

    # Rank rationale tokens (all selected tokens treated equally)
    rat_float = rationale_mask.float() * attention_mask.float()
    # Add small noise to break ties in ordering
    noise = torch.rand_like(rat_float) * 1e-6
    importance = rat_float + noise

    suff_curves = []
    comp_curves = []

    fractions = torch.linspace(0, 1, bins + 1, device=device)[1:]  # exclude 0

    for frac in fractions:
        # Sufficiency curve: keep only top-frac of rationale tokens
        k = max(1, int(frac.item() * rat_float.sum(dim=-1).max().item()))
        _, topk_idx = importance.topk(k, dim=-1)
        keep = torch.zeros_like(input_ids, dtype=torch.bool)
        keep.scatter_(1, topk_idx, True)
        keep = keep & attention_mask.bool()

        s_ids, s_attn = _mask_input(input_ids, attention_mask, keep)
        out_s = model(input_ids=s_ids, attention_mask=s_attn)
        probs_s = F.softmax(out_s["logits"], dim=-1)
        prob_s = probs_s.gather(1, preds.unsqueeze(1)).squeeze(1)
        suff_curves.append(prob_pred_full - prob_s)

        # Comprehensiveness curve: remove top-frac of rationale tokens
        remove = torch.zeros_like(input_ids, dtype=torch.bool)
        remove.scatter_(1, topk_idx, True)
        remaining = (~remove) & attention_mask.bool()

        c_ids, c_attn = _mask_input(input_ids, attention_mask, remaining)
        out_c = model(input_ids=c_ids, attention_mask=c_attn)
        probs_c = F.softmax(out_c["logits"], dim=-1)
        prob_c = probs_c.gather(1, preds.unsqueeze(1)).squeeze(1)
        comp_curves.append(prob_pred_full - prob_c)

    # Stack: (batch, bins)
    suff_out = torch.stack(suff_curves, dim=-1)
    comp_out = torch.stack(comp_curves, dim=-1)
    return suff_out, comp_out
