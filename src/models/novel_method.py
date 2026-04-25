"""Novel method: three-view faithfulness-regularized classifier.

The thesis contribution. Trains an encoder classifier with a differentiable
rationale extractor and a multi-objective loss:

    L = L_pred(full) + λ_s·L_suff(rat-only) + λ_c·L_comp(complement-only)
        + λ_r·L_sparsity(z) + λ_k·L_contiguity(z)

The rationale mask z is produced by a Gumbel-Softmax extractor (no gold labels needed).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

from src.models.rationale_extractor import GumbelRationaleExtractor
from src.losses.faithfulness import (
    sufficiency_loss,
    comprehensiveness_loss,
    sparsity_loss,
    contiguity_loss,
)


class FaithfulClassifier(nn.Module):
    """Three-view faithfulness-regularized classifier.

    Args:
        model_name: HuggingFace encoder model ID.
        num_labels: Number of output classes.
        lambda_s: Weight for sufficiency loss.
        lambda_c: Weight for comprehensiveness loss.
        lambda_r: Weight for sparsity loss.
        lambda_k: Weight for contiguity loss.
        target_ratio: Target rationale selection ratio.
        init_temperature: Initial Gumbel-Softmax temperature.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        lambda_s: float = 1.0,
        lambda_c: float = 1.0,
        lambda_r: float = 0.5,
        lambda_k: float = 0.1,
        target_ratio: float = 0.2,
        init_temperature: float = 1.0,
        dropout: float = 0.1,
        use_lora: bool = False,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        hidden_size = self.config.hidden_size
        self.num_labels = num_labels
        self._use_lora = use_lora
        self._is_decoder_only = use_lora  # LoRA models are decoder-only

        if use_lora:
            from peft import LoraConfig, TaskType, get_peft_model
            base_model = AutoModel.from_pretrained(model_name, dtype=torch.float32)
            lora_config = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                bias="none", task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.encoder = get_peft_model(base_model, lora_config)
        else:
            self.encoder = AutoModel.from_pretrained(model_name)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

        self.extractor = GumbelRationaleExtractor(
            hidden_size=hidden_size,
            init_temperature=init_temperature,
            dropout=dropout,
        )

        self.lambda_s = lambda_s
        self.lambda_c = lambda_c
        self.lambda_r = lambda_r
        self.lambda_k = lambda_k
        self.target_ratio = target_ratio

    def _encode_and_classify(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input and return (logits, hidden_states)."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        if self._is_decoder_only:
            # Mean pooling for decoder-only models
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-8)
        else:
            # [CLS] token for encoder models
            pooled = hidden[:, 0, :]

        logits = self.classifier(pooled)
        return logits, hidden

    def _mask_input(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        z: torch.Tensor,
        pad_token_id: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask input_ids using rationale mask z.

        Replaces non-selected tokens with pad, preserving special tokens.
        For encoder models: keeps [CLS] (pos 0) and [SEP] (token_id=2).
        For decoder-only models: no special tokens to preserve.
        """
        keep = z > 0.5

        if not self._is_decoder_only:
            # Preserve [CLS] and [SEP] for encoder models
            special = torch.zeros_like(input_ids, dtype=torch.bool)
            special[:, 0] = True  # [CLS]
            special = special | (input_ids == 2)  # [SEP]
            keep = keep | special

        masked_ids = input_ids.clone()
        masked_ids[~keep] = pad_token_id
        masked_attn = attention_mask.clone()
        masked_attn[~keep] = 0
        return masked_ids, masked_attn

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor | None]:
        # === View 1: Full input ===
        logits_full, hidden_full = self._encode_and_classify(input_ids, attention_mask)

        # === Extract rationale ===
        z = self.extractor(hidden_full, attention_mask)

        loss = None
        loss_dict = {}

        if labels is not None:
            # L_pred: standard CE on full input
            l_pred = F.cross_entropy(logits_full, labels)
            loss_dict["l_pred"] = l_pred.item()
            loss = l_pred

            # === View 2: Rationale-only ===
            rat_ids, rat_attn = self._mask_input(input_ids, attention_mask, z)
            logits_rat, _ = self._encode_and_classify(rat_ids, rat_attn)
            l_suff = sufficiency_loss(logits_rat, labels)
            loss_dict["l_suff"] = l_suff.item()
            loss = loss + self.lambda_s * l_suff

            # === View 3: Complement-only ===
            z_comp = (1.0 - z) * attention_mask.float()
            comp_ids, comp_attn = self._mask_input(input_ids, attention_mask, z_comp)
            logits_comp, _ = self._encode_and_classify(comp_ids, comp_attn)
            l_comp = comprehensiveness_loss(logits_comp, self.num_labels)
            loss_dict["l_comp"] = l_comp.item()
            loss = loss + self.lambda_c * l_comp

            # === Regularizers ===
            l_sparsity = sparsity_loss(z, attention_mask, self.target_ratio)
            loss_dict["l_sparsity"] = l_sparsity.item()
            loss = loss + self.lambda_r * l_sparsity

            l_contig = contiguity_loss(z, attention_mask)
            loss_dict["l_contig"] = l_contig.item()
            loss = loss + self.lambda_k * l_contig

        return {
            "loss": loss,
            "logits": logits_full,
            "rationale_mask": z,
            "loss_dict": loss_dict,
        }

    def get_rationale(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract binary rationale mask at eval time."""
        self.eval()
        with torch.no_grad():
            _, hidden = self._encode_and_classify(input_ids, attention_mask)
            z = self.extractor(hidden, attention_mask)
        return z.bool()

    def anneal_temperature(self, factor: float = 0.95) -> float:
        """Anneal extractor temperature. Call once per epoch."""
        return self.extractor.anneal_temperature(factor)
