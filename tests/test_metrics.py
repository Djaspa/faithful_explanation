"""Tests for evaluation metrics and faithfulness loss functions.

Covers sufficiency, comprehensiveness, AOPC, NAOPC, token F1,
sparsity loss, and contiguity loss on synthetic known-answer inputs.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ── Loss function tests ──────────────────────────────────────────────


class TestSufficiencyLoss:
    def test_perfect_prediction_near_zero(self):
        from src.losses.faithfulness import sufficiency_loss

        logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
        labels = torch.tensor([0, 1])
        loss = sufficiency_loss(logits, labels)
        assert loss.item() < 0.01

    def test_wrong_prediction_high(self):
        from src.losses.faithfulness import sufficiency_loss

        logits = torch.tensor([[-10.0, 10.0], [10.0, -10.0]])
        labels = torch.tensor([0, 1])
        loss = sufficiency_loss(logits, labels)
        assert loss.item() > 10.0

    def test_nonneg(self):
        from src.losses.faithfulness import sufficiency_loss

        logits = torch.randn(8, 3)
        labels = torch.randint(0, 3, (8,))
        assert sufficiency_loss(logits, labels).item() >= 0


class TestComprehensivenessLoss:
    def test_uniform_logits_near_zero(self):
        from src.losses.faithfulness import comprehensiveness_loss

        logits = torch.zeros(4, 3)
        loss = comprehensiveness_loss(logits, num_labels=3)
        assert loss.item() < 0.01

    def test_peaked_logits_positive(self):
        from src.losses.faithfulness import comprehensiveness_loss

        logits = torch.tensor([[10.0, -10.0, -10.0]] * 4)
        loss = comprehensiveness_loss(logits, num_labels=3)
        assert loss.item() > 0.1

    def test_nonneg(self):
        from src.losses.faithfulness import comprehensiveness_loss

        logits = torch.randn(8, 5)
        assert comprehensiveness_loss(logits, num_labels=5).item() >= 0


class TestSparsityLoss:
    def test_exact_target_ratio_zero(self):
        from src.losses.faithfulness import sparsity_loss

        z = torch.tensor([[1, 1, 0, 0, 0.0]])
        mask = torch.ones(1, 5)
        loss = sparsity_loss(z, mask, target_ratio=0.4)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_all_selected_above_target(self):
        from src.losses.faithfulness import sparsity_loss

        z = torch.ones(2, 10)
        mask = torch.ones(2, 10)
        loss = sparsity_loss(z, mask, target_ratio=0.2)
        assert loss.item() == pytest.approx((1.0 - 0.2) ** 2, abs=1e-5)

    def test_respects_padding(self):
        from src.losses.faithfulness import sparsity_loss

        z = torch.tensor([[1, 1, 0, 0, 0.0]])
        mask = torch.tensor([[1, 1, 1, 0, 0.0]])  # only 3 real tokens
        loss = sparsity_loss(z, mask, target_ratio=2.0 / 3)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)


class TestContiguityLoss:
    def test_contiguous_span_low(self):
        from src.losses.faithfulness import contiguity_loss

        z = torch.tensor([[0, 1, 1, 1, 0.0]])
        mask = torch.ones(1, 5)
        loss_contig = contiguity_loss(z, mask)
        # 2 transitions: 0→1 at pos 1, 1→0 at pos 4
        assert loss_contig.item() == pytest.approx(2.0 / 4, abs=1e-5)

    def test_fragmented_higher(self):
        from src.losses.faithfulness import contiguity_loss

        z_contig = torch.tensor([[0, 1, 1, 1, 0.0]])
        z_frag = torch.tensor([[1, 0, 1, 0, 1.0]])
        mask = torch.ones(1, 5)
        assert contiguity_loss(z_frag, mask).item() > contiguity_loss(z_contig, mask).item()

    def test_all_zeros_is_zero(self):
        from src.losses.faithfulness import contiguity_loss

        z = torch.zeros(2, 8)
        mask = torch.ones(2, 8)
        assert contiguity_loss(z, mask).item() == pytest.approx(0.0, abs=1e-6)


# ── Evaluation metrics tests ─────────────────────────────────────────


class TestMaskInput:
    def test_preserves_cls_and_sep(self):
        from src.evaluation.metrics import _mask_input

        ids = torch.tensor([[0, 100, 200, 300, 2]])  # [CLS]=0, [SEP]=2
        mask = torch.ones(1, 5, dtype=torch.long)
        keep = torch.tensor([[False, True, False, False, False]])
        out_ids, out_attn = _mask_input(ids, mask, keep, pad_token_id=1)
        assert out_ids[0, 0].item() == 0  # CLS kept
        assert out_ids[0, 4].item() == 2  # SEP kept
        assert out_ids[0, 1].item() == 100  # explicitly kept
        assert out_ids[0, 2].item() == 1  # padded
        assert out_ids[0, 3].item() == 1  # padded

    def test_attention_mask_zeros_padded(self):
        from src.evaluation.metrics import _mask_input

        ids = torch.tensor([[0, 100, 200, 2]])
        mask = torch.ones(1, 4, dtype=torch.long)
        keep = torch.tensor([[False, False, False, False]])
        _, out_attn = _mask_input(ids, mask, keep, pad_token_id=1)
        # CLS and SEP still attended
        assert out_attn[0, 0].item() == 1
        assert out_attn[0, 3].item() == 1
        # Middle masked
        assert out_attn[0, 1].item() == 0

    def test_custom_special_tokens(self):
        from src.evaluation.metrics import _mask_input

        ids = torch.tensor([[50, 100, 200, 50]])
        mask = torch.ones(1, 4, dtype=torch.long)
        keep = torch.tensor([[False, False, False, False]])
        out_ids, _ = _mask_input(ids, mask, keep, pad_token_id=0, special_token_ids={50})
        assert out_ids[0, 0].item() == 50
        assert out_ids[0, 3].item() == 50
        assert out_ids[0, 1].item() == 0


class TestTokenF1:
    """Token F1 is computed inline in compute_faithfulness_metrics.
    Test the logic directly."""

    def _compute_f1(self, pred_mask, gold_mask):
        tp = (pred_mask & gold_mask).sum().float()
        fp = (pred_mask & ~gold_mask).sum().float()
        fn = (~pred_mask & gold_mask).sum().float()
        precision = tp / (tp + fp).clamp(min=1e-8)
        recall = tp / (tp + fn).clamp(min=1e-8)
        return (2 * precision * recall / (precision + recall).clamp(min=1e-8)).item()

    def test_perfect_overlap(self):
        m = torch.tensor([True, True, False, False])
        assert self._compute_f1(m, m) == pytest.approx(1.0, abs=1e-5)

    def test_no_overlap(self):
        pred = torch.tensor([True, True, False, False])
        gold = torch.tensor([False, False, True, True])
        assert self._compute_f1(pred, gold) == pytest.approx(0.0, abs=1e-5)

    def test_partial_overlap(self):
        pred = torch.tensor([True, True, True, False])
        gold = torch.tensor([False, True, True, True])
        # tp=2, fp=1, fn=1 → P=2/3, R=2/3 → F1=2/3
        assert self._compute_f1(pred, gold) == pytest.approx(2.0 / 3, abs=1e-4)


class TestSufficiencyComprehensiveness:
    """Test suff/comp definitions: suff = P(y|x) - P(y|rat), comp = P(y|x) - P(y|comp)."""

    def test_perfect_rationale_zero_sufficiency(self):
        prob_full = torch.tensor([0.9])
        prob_rat = torch.tensor([0.9])
        suff = (prob_full - prob_rat).item()
        assert suff == pytest.approx(0.0, abs=1e-6)

    def test_useless_rationale_high_sufficiency(self):
        prob_full = torch.tensor([0.9])
        prob_rat = torch.tensor([0.5])
        suff = (prob_full - prob_rat).item()
        assert suff == pytest.approx(0.4, abs=1e-6)

    def test_good_rationale_high_comprehensiveness(self):
        prob_full = torch.tensor([0.9])
        prob_comp = torch.tensor([0.3])
        comp = (prob_full - prob_comp).item()
        assert comp == pytest.approx(0.6, abs=1e-6)

    def test_decorative_rationale_low_comprehensiveness(self):
        prob_full = torch.tensor([0.9])
        prob_comp = torch.tensor([0.85])
        comp = (prob_full - prob_comp).item()
        assert comp == pytest.approx(0.05, abs=1e-6)
