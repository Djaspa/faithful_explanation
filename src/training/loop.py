"""Generic training loop for all models (baselines + novel method)."""

from __future__ import annotations

import time
from typing import Any

import mlflow
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.utils.device import get_device


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    max_grad_norm: float = 1.0,
    forward_kwargs: dict | None = None,
    accum_steps: int = 1,
) -> dict[str, float]:
    """Train for one epoch. Returns dict of average metrics.

    accum_steps > 1 accumulates gradients over that many micro-batches before
    an optimizer step, emulating a larger effective batch size under tight VRAM.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    forward_kwargs = forward_kwargs or {}
    optimizer.zero_grad()

    for i, batch in enumerate(tqdm(loader, desc="Train", leave=False)):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, **forward_kwargs)
        loss = out["loss"]

        (loss / accum_steps).backward()
        if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * batch["labels"].size(0)
        preds = out["logits"].argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += batch["labels"].size(0)

    return {
        "train_loss": total_loss / max(total, 1),
        "train_acc": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    forward_kwargs: dict | None = None,
) -> dict[str, float]:
    """Evaluate model. Returns dict of average metrics."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    forward_kwargs = forward_kwargs or {}

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, **forward_kwargs)

        if out.get("loss") is not None:
            total_loss += out["loss"].item() * batch["labels"].size(0)
        preds = out["logits"].argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += batch["labels"].size(0)

    return {
        "val_loss": total_loss / max(total, 1),
        "val_acc": correct / max(total, 1),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 5,
    lr: float = 2e-5,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    device: torch.device | None = None,
    checkpoint_dir: str | None = None,
    run_name: str = "run",
    forward_kwargs: dict | None = None,
    patience: int = 3,
    accum_steps: int = 1,
) -> dict[str, Any]:
    """Full training run with MLflow logging and early stopping.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        num_epochs: Maximum epochs.
        lr: Learning rate for AdamW.
        warmup_ratio: Fraction of steps for linear warmup.
        device: Device to use (auto-detect if None).
        checkpoint_dir: If set, save best model here.
        run_name: Name for MLflow run.
        forward_kwargs: Extra kwargs passed to model.forward().
        patience: Early stopping patience (epochs without val_acc improvement).

    Returns:
        Dict with best metrics and training history.
    """
    if device is None:
        device = get_device()

    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Optimizer steps per epoch = ceil(micro_batches / accum_steps)
    steps_per_epoch = -(-len(train_loader) // accum_steps)
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0
    history: list[dict] = []

    for epoch in range(num_epochs):
        t0 = time.time()

        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, device, max_grad_norm,
            forward_kwargs, accum_steps,
        )
        val_metrics = evaluate(model, val_loader, device, forward_kwargs)

        elapsed = time.time() - t0
        metrics = {**train_metrics, **val_metrics, "epoch": epoch + 1, "epoch_time": elapsed}
        history.append(metrics)

        # Log to MLflow
        for k, v in metrics.items():
            mlflow.log_metric(k, v, step=epoch + 1)

        print(
            f"Epoch {epoch+1}/{num_epochs} — "
            f"train_loss={metrics['train_loss']:.4f} train_acc={metrics['train_acc']:.4f} "
            f"val_loss={metrics['val_loss']:.4f} val_acc={metrics['val_acc']:.4f} "
            f"({elapsed:.1f}s)"
        )

        # Early stopping
        if val_metrics["val_acc"] > best_val_acc:
            best_val_acc = val_metrics["val_acc"]
            best_epoch = epoch + 1
            no_improve = 0
            if checkpoint_dir:
                torch.save(model.state_dict(), f"{checkpoint_dir}/{run_name}_best.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1} (best: epoch {best_epoch})")
                break

    return {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "history": history,
    }
