"""Factory for creating encoder backbones.

Supports two backbone types:
- RoBERTa-base: standard encoder (EncoderClassifier)
- Qwen2.5-0.5B: decoder-only with LoRA (LoRAEncoderClassifier)
"""

from __future__ import annotations

BACKBONE_CONFIGS = {
    "roberta": {
        "model_name": "roberta-base",
        "type": "encoder",
        "pad_token_id": 1,
        "sep_token_id": 2,
    },
    "qwen": {
        "model_name": "Qwen/Qwen2.5-0.5B",
        "type": "decoder",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "v_proj"],
    },
}


def get_backbone_config(backbone: str) -> dict:
    """Get configuration for a backbone."""
    if backbone in BACKBONE_CONFIGS:
        return BACKBONE_CONFIGS[backbone]
    # Treat as direct HuggingFace model name
    return {"model_name": backbone, "type": "encoder"}


def is_decoder_only(backbone: str) -> bool:
    """Check if backbone is a decoder-only model."""
    return get_backbone_config(backbone).get("type") == "decoder"


def get_model_name(backbone: str) -> str:
    """Get HuggingFace model name from backbone key."""
    return get_backbone_config(backbone)["model_name"]
