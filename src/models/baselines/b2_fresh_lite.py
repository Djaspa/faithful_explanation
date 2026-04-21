"""B2: FRESH-lite — faithful-by-construction rationale pipeline (simplified).

Three-stage pipeline with shared encoder backbone:
1. Support: train classifier on full input (reuse B0)
2. Extract: select top-k tokens by importance (post-hoc from support model)
3. Predict: train classifier on extracted tokens only

This is a simplified version of FRESH (Jain et al., 2020) that shares the
backbone across stages and uses gradient × input instead of a separate extractor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoder import EncoderClassifier


class FreshLite(nn.Module):
    """FRESH-lite: extract-then-predict with shared encoder.

    At training time: trains on rationale-masked inputs only.
    At inference time: extracts rationale from support model, then predicts.

    Args:
        model_name: HuggingFace model ID.
        num_labels: Number of output classes.
        extract_ratio: Fraction of tokens to select as rationale.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        num_labels: int = 2,
        extract_ratio: float = 0.2,
        use_lora: bool = False,
    ) -> None:
        super().__init__()
        if use_lora:
            from src.models.lora_encoder import LoRAEncoderClassifier

            def encoder_cls(**kw):
                return LoRAEncoderClassifier(**kw)
        else:

            def encoder_cls(**kw):
                return EncoderClassifier(**kw)

        # Support model (provides rationale extraction via saliency)
        self.support = encoder_cls(
            model_name=model_name, num_labels=num_labels, rationale_head=False
        )
        # Predictor model (classifies from rationale tokens only)
        self.predictor = encoder_cls(
            model_name=model_name, num_labels=num_labels, rationale_head=False
        )
        self.extract_ratio = extract_ratio
        self._is_decoder_only = use_lora

    def _mask_input(self, input_ids, attention_mask, rationale_mask, pad_token_id=1):
        """Replace non-rationale tokens with pad, keep rationale + special tokens."""
        keep = rationale_mask

        if not getattr(self, '_is_decoder_only', False):
            # Keep [CLS], [SEP] for encoder models (RoBERTa)
            special_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            special_mask[:, 0] = True  # [CLS]
            sep_mask = (input_ids == 2)  # [SEP] token_id=2 for RoBERTa
            special_mask = special_mask | sep_mask
            keep = keep | special_mask

        masked_ids = input_ids.clone()
        masked_ids[~keep] = pad_token_id
        masked_attn = attention_mask.clone()
        masked_attn[~keep] = 0

        return masked_ids, masked_attn

    def forward(
        self,
        input_ids,
        attention_mask,
        labels=None,
        rationale_mask=None,
        phase="predict",
        **kwargs,
    ):
        """Forward pass.

        Args:
            phase: "support" to train the support model on full input,
                   "predict" to train the predictor on rationale-masked input.
        """
        if phase == "support":
            out = self.support(input_ids=input_ids, attention_mask=attention_mask)
            logits = out["logits"]
            loss = F.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

        # Predict phase: mask input to rationale tokens only
        if rationale_mask is None:
            # Extract rationale from support model
            rationale_mask = self._extract_rationale(input_ids, attention_mask)

        masked_ids, masked_attn = self._mask_input(
            input_ids, attention_mask, rationale_mask
        )
        out = self.predictor(input_ids=masked_ids, attention_mask=masked_attn)
        logits = out["logits"]
        loss = F.cross_entropy(logits, labels) if labels is not None else None

        return {"loss": loss, "logits": logits, "rationale_mask": rationale_mask}

    @torch.no_grad()
    def _extract_rationale(self, input_ids, attention_mask):
        """Use support model saliency to extract top-k rationale mask."""
        scores = self.support.get_post_hoc_rationale(input_ids, attention_mask)
        k = max(1, int(input_ids.size(1) * self.extract_ratio))
        _, top_indices = scores.topk(k, dim=-1)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(1, top_indices, True)
        return mask

    def get_rationale(self, input_ids, attention_mask):
        """Return the extracted rationale mask."""
        return self._extract_rationale(input_ids, attention_mask)
