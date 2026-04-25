"""Tests for LoRA encoder and backbone-agnostic model wrappers."""

import pytest
import torch


@pytest.fixture(scope="module")
def qwen_model_name():
    return "Qwen/Qwen2.5-0.5B"


class TestLoRAEncoder:
    """Test LoRAEncoderClassifier."""

    def test_instantiation(self, qwen_model_name):
        from src.models.lora_encoder import LoRAEncoderClassifier

        model = LoRAEncoderClassifier(qwen_model_name, num_labels=2)
        assert model is not None
        assert model._is_decoder_only is True

    def test_forward_pass(self, qwen_model_name):
        from src.models.lora_encoder import LoRAEncoderClassifier

        model = LoRAEncoderClassifier(qwen_model_name, num_labels=3)
        ids = torch.randint(0, 1000, (2, 16))
        mask = torch.ones_like(ids)
        out = model(ids, mask)
        assert out["logits"].shape == (2, 3)

    def test_rationale_head(self, qwen_model_name):
        from src.models.lora_encoder import LoRAEncoderClassifier

        model = LoRAEncoderClassifier(qwen_model_name, num_labels=2, rationale_head=True)
        ids = torch.randint(0, 1000, (2, 16))
        mask = torch.ones_like(ids)
        out = model(ids, mask)
        assert "rationale_logits" in out
        assert out["rationale_logits"].shape == (2, 16)

    def test_trainable_params_are_small(self, qwen_model_name):
        from src.models.lora_encoder import LoRAEncoderClassifier

        model = LoRAEncoderClassifier(qwen_model_name, num_labels=2)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # LoRA should make <5% of params trainable
        assert trainable / total < 0.05


class TestBaselineWithLoRA:
    """Test all baselines with use_lora=True."""

    def test_b0_lora(self, qwen_model_name):
        from src.models.baselines.b0_vanilla import VanillaClassifier

        model = VanillaClassifier(qwen_model_name, 2, use_lora=True)
        ids = torch.randint(0, 1000, (2, 16))
        mask = torch.ones_like(ids)
        labels = torch.tensor([0, 1])
        out = model(ids, mask, labels=labels)
        assert out["loss"] is not None
        assert out["logits"].shape == (2, 2)

    def test_b1_lora(self, qwen_model_name):
        from src.models.baselines.b1_supervised_rationale import SupervisedRationale

        model = SupervisedRationale(qwen_model_name, 2, use_lora=True)
        ids = torch.randint(0, 1000, (2, 16))
        mask = torch.ones_like(ids)
        labels = torch.tensor([0, 1])
        rat = torch.zeros(2, 16, dtype=torch.bool)
        rat[:, 2:6] = True
        out = model(ids, mask, labels=labels, rationale_mask=rat)
        assert out["loss"] is not None

    def test_novel_lora(self, qwen_model_name):
        from src.models.novel_method import FaithfulClassifier

        model = FaithfulClassifier(qwen_model_name, 2, use_lora=True)
        ids = torch.randint(0, 1000, (2, 16))
        mask = torch.ones_like(ids)
        labels = torch.tensor([0, 1])
        out = model(ids, mask, labels=labels)
        assert out["loss"] is not None
        assert out["rationale_mask"].shape == (2, 16)
        assert "l_suff" in out["loss_dict"]
