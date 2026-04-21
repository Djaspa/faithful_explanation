"""B1: Supervised rationale — joint prediction + token-level BCE on gold rationales."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoder import EncoderClassifier


class SupervisedRationale(nn.Module):
    """Dual-head model: classification + supervised rationale extraction.

    Trains a token-level binary head against gold rationale annotations
    alongside the classification objective.

    Args:
        model_name: HuggingFace model ID.
        num_labels: Number of output classes.
        rationale_weight: Weight of the rationale BCE loss relative to CE.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        rationale_weight: float = 1.0,
        use_lora: bool = False,
    ) -> None:
        super().__init__()
        self.model: nn.Module
        if use_lora:
            from src.models.lora_encoder import LoRAEncoderClassifier
            self.model = LoRAEncoderClassifier(
                model_name=model_name,
                num_labels=num_labels,
                rationale_head=True,
            )
        else:
            self.model = EncoderClassifier(
                model_name=model_name,
                num_labels=num_labels,
                rationale_head=True,
            )
        self.rationale_weight = rationale_weight

    def forward(self, input_ids, attention_mask, labels=None, rationale_mask=None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        rat_logits = out["rationale_logits"]

        loss = None
        loss_dict = {}

        if labels is not None:
            ce_loss = F.cross_entropy(logits, labels)
            loss_dict["ce_loss"] = ce_loss.item()
            loss = ce_loss

        if rationale_mask is not None and labels is not None:
            # BCE loss on rationale predictions, masked by attention
            rat_targets = rationale_mask.float()
            rat_loss = F.binary_cross_entropy_with_logits(
                rat_logits, rat_targets, weight=attention_mask.float(), reduction="sum"
            )
            rat_loss = rat_loss / attention_mask.float().sum()
            loss_dict["rationale_loss"] = rat_loss.item()
            loss = loss + self.rationale_weight * rat_loss

        return {"loss": loss, "logits": logits, "rationale_logits": rat_logits, "loss_dict": loss_dict}

    def get_rationale(self, input_ids, attention_mask, threshold=0.5):
        """Predicted rationale from the trained head."""
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.sigmoid(out["rationale_logits"])
        return (probs > threshold) & attention_mask.bool()
