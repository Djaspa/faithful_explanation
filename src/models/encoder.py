"""Shared encoder wrapper for classification with optional rationale head."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class EncoderClassifier(nn.Module):
    """Transformer encoder + classification head.

    Optionally includes a token-level rationale head (for B1 supervised rationale).

    Args:
        model_name: HuggingFace model identifier (e.g. "roberta-base").
        num_labels: Number of output classes.
        rationale_head: If True, add a per-token binary rationale predictor.
        dropout: Dropout probability for classification head.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        rationale_head: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

        self.has_rationale_head = rationale_head
        if rationale_head:
            self.rationale_predictor = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Returns dict with:
            logits: (batch, num_labels) classification logits
            rationale_logits: (batch, seq_len) if rationale_head is True
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (batch, seq_len, hidden)

        # [CLS] token for classification
        cls_hidden = hidden[:, 0, :]
        logits = self.classifier(cls_hidden)

        result = {"logits": logits}

        if self.has_rationale_head:
            rat_logits = self.rationale_predictor(hidden).squeeze(-1)  # (batch, seq_len)
            result["rationale_logits"] = rat_logits

        return result

    def get_post_hoc_rationale(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gradient × input saliency scores for post-hoc rationale.

        Returns:
            scores: (batch, seq_len) importance scores (higher = more important).
        """
        self.eval()
        with torch.enable_grad():
            input_ids = input_ids.clone()
            embeds = self.encoder.embeddings(input_ids)
            embeds.requires_grad_(True)
            embeds.retain_grad()

            outputs = self.encoder(inputs_embeds=embeds, attention_mask=attention_mask)
            cls_hidden = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(cls_hidden)
            pred = logits.argmax(dim=-1)

            # Backprop from predicted class logit
            selected_logits = logits.gather(1, pred.unsqueeze(1)).sum()
            selected_logits.backward()

            # Gradient × input norm
            grad = embeds.grad  # (batch, seq_len, hidden)
            scores = (grad * embeds).sum(dim=-1).abs()  # (batch, seq_len)
            scores = scores * attention_mask.float()

        return scores.detach()
