"""Device detection for MPS (Apple Silicon), CUDA, or CPU."""

from __future__ import annotations

import os

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Return the best available torch device.

    Args:
        prefer: "auto" (default), "mps", "cuda", or "cpu".

    Returns:
        A torch.device. Raises RuntimeError if an explicit preference is unavailable.
    """
    if prefer == "cpu":
        return torch.device("cpu")

    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")

    if prefer == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def enable_mps_fallback() -> None:
    """Set PYTORCH_ENABLE_MPS_FALLBACK=1 so unsupported ops fall back to CPU.

    Must be called before any MPS tensor is created to take effect.
    """
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def device_info() -> dict:
    """Return a dict of device-related diagnostic info for logging."""
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_built": torch.backends.mps.is_built(),
    }
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info
