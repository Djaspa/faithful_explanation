"""Tests for the novel three-view faithfulness-regularized classifier."""

import pytest
import torch


@pytest.fixture
def model():
    from src.models.novel_method import FaithfulClassifier
    return FaithfulClassifier(
        model_name="roberta-base",
        num_labels=2,
        lambda_s=1.0,
        lambda_c=1.0,
        lambda_r=0.5,
        lambda_k=0.1,
        target_ratio=0.3,
    )


@pytest.fixture
def batch():
    ids = torch.randint(3, 1000, (4, 20))
    ids[:, 0] = 0  # [CLS]
    ids[:, -1] = 2  # [SEP]
    mask = torch.ones(4, 20, dtype=torch.long)
    mask[:, -3:] = 0  # simulate padding
    labels = torch.tensor([0, 1, 0, 1])
    return ids, mask, labels


class TestThreeViewForwardPass:
    """Output shapes and keys from forward with labels."""

    def test_output_keys(self, model, batch):
        ids, mask, labels = batch
        out = model(ids, mask, labels=labels)
        assert "loss" in out
        assert "logits" in out
        assert "rationale_mask" in out
        assert "loss_dict" in out

    def test_logits_shape(self, model, batch):
        ids, mask, labels = batch
        out = model(ids, mask, labels=labels)
        assert out["logits"].shape == (4, 2)

    def test_rationale_mask_shape(self, model, batch):
        ids, mask, labels = batch
        out = model(ids, mask, labels=labels)
        assert out["rationale_mask"].shape == (4, 20)

    def test_rationale_mask_binary_in_train(self, model, batch):
        ids, mask, labels = batch
        model.train()
        out = model(ids, mask, labels=labels)
        z = out["rationale_mask"]
        assert torch.all((z == 0) | (z == 1))

    def test_rationale_mask_zeros_on_padding(self, model, batch):
        ids, mask, labels = batch
        model.train()
        out = model(ids, mask, labels=labels)
        z = out["rationale_mask"]
        pad_positions = mask == 0
        assert torch.all(z[pad_positions] == 0)

    def test_loss_dict_components(self, model, batch):
        ids, mask, labels = batch
        out = model(ids, mask, labels=labels)
        expected = {"l_pred", "l_suff", "l_comp", "l_sparsity", "l_contig"}
        assert set(out["loss_dict"].keys()) == expected

    def test_no_loss_without_labels(self, model, batch):
        ids, mask, _ = batch
        out = model(ids, mask)
        assert out["loss"] is None
        assert out["loss_dict"] == {}


class TestGumbelGradientFlow:
    """Gumbel-Softmax extractor must pass gradients to encoder."""

    def test_loss_requires_grad(self, model, batch):
        ids, mask, labels = batch
        model.train()
        out = model(ids, mask, labels=labels)
        assert out["loss"].requires_grad

    def test_backward_produces_encoder_grads(self, model, batch):
        ids, mask, labels = batch
        model.train()
        model.zero_grad()
        out = model(ids, mask, labels=labels)
        out["loss"].backward()

        encoder_params = list(model.encoder.parameters())
        grads = [p.grad for p in encoder_params if p.grad is not None]
        assert len(grads) > 0, "No gradients reached encoder"

    def test_backward_produces_extractor_grads(self, model, batch):
        ids, mask, labels = batch
        model.train()
        model.zero_grad()
        out = model(ids, mask, labels=labels)
        out["loss"].backward()

        extractor_params = list(model.extractor.parameters())
        grads = [p.grad for p in extractor_params if p.grad is not None]
        assert len(grads) > 0, "No gradients reached extractor"


class TestLossComponentNonNegativity:
    """All five loss terms must be >= 0."""

    def test_all_components_nonneg(self, model, batch):
        ids, mask, labels = batch
        model.train()
        out = model(ids, mask, labels=labels)
        for name, val in out["loss_dict"].items():
            assert val >= 0, f"{name} is negative: {val}"

    def test_total_loss_nonneg(self, model, batch):
        ids, mask, labels = batch
        model.train()
        out = model(ids, mask, labels=labels)
        assert out["loss"].item() >= 0


class TestTemperatureAnnealing:
    """Gumbel temperature annealing behavior."""

    def test_anneal_decreases_temperature(self, model):
        t0 = model.extractor.temperature
        t1 = model.anneal_temperature(factor=0.5)
        assert t1 < t0
        assert t1 == pytest.approx(t0 * 0.5)

    def test_anneal_respects_min(self, model):
        for _ in range(200):
            model.anneal_temperature(factor=0.5)
        assert model.extractor.temperature >= model.extractor.min_temperature


class TestGetRationale:
    """Eval-time rationale extraction."""

    def test_get_rationale_returns_bool(self, model, batch):
        ids, mask, _ = batch
        z = model.get_rationale(ids, mask)
        assert z.dtype == torch.bool
        assert z.shape == (4, 20)
