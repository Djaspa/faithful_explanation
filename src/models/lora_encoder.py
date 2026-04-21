"""LoRA-adapted encoder for decoder-only models (e.g. Qwen2.5-0.5B).

Decoder-only LLMs need a different pooling strategy than BERT-style encoders:
- No [CLS] token; instead, we use mean pooling over token hidden states
- LoRA adapters are applied to reduce trainable parameters
- A classification head is added on top of the pooled representation
"""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModel


class LoRAEncoderClassifier(nn.Module):
    """Decoder-only LLM with LoRA + classification head.

    Uses mean pooling over hidden states instead of [CLS] token.

    Args:
        model_name: HuggingFace model identifier (e.g. "Qwen/Qwen2.5-0.5B").
        num_labels: Number of output classes.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha (scaling factor).
        lora_dropout: Dropout probability for LoRA layers.
        lora_target_modules: Which modules to apply LoRA to.
        rationale_head: If True, add a per-token binary rationale predictor.
        dropout: Dropout probability for classification head.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        num_labels: int = 2,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | None = None,
        rationale_head: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        base_model = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        hidden_size = self.config.hidden_size

        # Apply LoRA
        if lora_target_modules is None:
            # Default: attention projection layers (works for most models)
            lora_target_modules = ["q_proj", "v_proj"]

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.encoder = get_peft_model(base_model, lora_config)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

        # Optional rationale head
        self.has_rationale_head = rationale_head
        if rationale_head:
            self.rationale_predictor = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )

        # Track model type for special token handling
        self._is_decoder_only = True

    def _pool(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mean pooling over non-padded token positions."""
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
        lengths = mask_expanded.sum(dim=1).clamp(min=1e-8)
        return sum_hidden / lengths

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with mean pooling instead of [CLS]."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (batch, seq_len, hidden)

        # Mean pool for classification
        pooled = self._pool(hidden, attention_mask)
        logits = self.classifier(pooled)

        result = {"logits": logits}

        if self.has_rationale_head:
            rat_logits = self.rationale_predictor(hidden).squeeze(-1)
            result["rationale_logits"] = rat_logits

        return result

    def get_post_hoc_rationale(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Gradient x input saliency for post-hoc rationale extraction."""
        self.eval()
        with torch.enable_grad():
            input_ids = input_ids.clone()
            # Access base model embeddings through PEFT wrapper
            base_model = self.encoder.get_base_model()

            # Get the embedding layer — model architecture varies
            if hasattr(base_model, "embed_tokens"):
                embed_layer = base_model.embed_tokens
            elif hasattr(base_model, "model") and hasattr(base_model.model, "embed_tokens"):
                embed_layer = base_model.model.embed_tokens
            else:
                raise AttributeError("Cannot find embedding layer for this model")

            embeds = embed_layer(input_ids)  # type: ignore[operator]
            embeds.requires_grad_(True)
            embeds.retain_grad()

            outputs = self.encoder(inputs_embeds=embeds, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            pooled = self._pool(hidden, attention_mask)
            logits = self.classifier(pooled)
            pred = logits.argmax(dim=-1)

            selected_logits = logits.gather(1, pred.unsqueeze(1)).sum()
            selected_logits.backward()

            grad = embeds.grad
            scores = (grad * embeds).sum(dim=-1).abs()
            scores = scores * attention_mask.float()

        return scores.detach()

    def print_trainable_parameters(self) -> str:
        """Print LoRA trainable parameter summary."""
        return self.encoder.print_trainable_parameters()  # type: ignore[return-value]
