"""B0: Vanilla classifier — no rationale training signal, post-hoc saliency."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoder import EncoderClassifier


class VanillaClassifier(nn.Module):
    """Standard fine-tuned encoder for classification.

    Rationales are extracted post-hoc via gradient × input.
    """

    def __init__(self, model_name: str = "roberta-base", num_labels: int = 2, use_lora: bool = False) -> None:
        super().__init__()
        self.model: nn.Module
        if use_lora:
            from src.models.lora_encoder import LoRAEncoderClassifier
            self.model = LoRAEncoderClassifier(
                model_name=model_name,
                num_labels=num_labels,
                rationale_head=False,
            )
        else:
            self.model = EncoderClassifier(
                model_name=model_name,
                num_labels=num_labels,
                rationale_head=False,
            )

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out["logits"]

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return {"loss": loss, "logits": logits}

    def get_rationale(self, input_ids, attention_mask, top_k_ratio=0.2):
        """Post-hoc rationale via gradient × input, selecting top-k tokens."""
        scores = self.model.get_post_hoc_rationale(input_ids, attention_mask)
        k = max(1, int(input_ids.size(1) * top_k_ratio))
        _, top_indices = scores.topk(k, dim=-1)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(1, top_indices, True)
        return mask
