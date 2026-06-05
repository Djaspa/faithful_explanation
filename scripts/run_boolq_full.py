"""BoolQ full-passage rerun: Qwen-only, untruncated context.

The original main run (scripts/run_main.py) truncated BoolQ to 512 tokens, far
below the 3,650-token average passage length, driving accuracy to near-random.
This script reruns BoolQ on the Qwen2.5-0.5B backbone with a long context window
so the passage actually fits, isolating whether the method holds once truncation
is removed.

Scope decisions (see notes/experiment-report.md analysis):
  - Qwen only. RoBERTa-base caps at 512 position embeddings and cannot represent
    long passages without swapping to a long-context encoder; it also collapsed
    at 512, so it is dropped here.
  - Two cells only: B0 (Novel's headline baseline) and Novel (the contribution).
    B1 and B2 fail structurally on the decoder-only backbone on Movies/Qwen
    (B1 rationale decorative, B2 near-random accuracy); longer context cannot
    rescue an architecture failure, so they add no comparison axis.

Outputs are written to a SEPARATE folder (outputs/boolq_full/) and a SEPARATE
MLflow experiment so the original 512-token run is preserved intact.

Usage:
    PYTHONPATH=. uv run python scripts/run_boolq_full.py --method novel
    PYTHONPATH=. uv run python scripts/run_boolq_full.py --all
    PYTHONPATH=. uv run python scripts/run_boolq_full.py --all --max-length 4096
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import json
import time
from pathlib import Path

import mlflow
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS
from src.data.tokenization import EraserDataset
from src.evaluation.metrics import compute_faithfulness_metrics
from src.models.backbone_factory import get_model_name
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.novel_method import FaithfulClassifier
from src.training.loop import train
from src.utils.device import get_device
from src.utils.seed import set_seed

# ── Config ──────────────────────────────────────────────────────────────
DATASET = "boolq"
BACKBONE = "qwen"
SEED = 42
NUM_EPOCHS = 5
PATIENCE = 3
LR = 2e-5

# Long context to fit BoolQ passages (avg 3,650 tokens). 2048 covers the bulk
# while staying within a single 24 GB GPU; bump to 4096 if VRAM allows.
DEFAULT_MAX_LENGTH = 2048

# Effective batch size 8, kept identical to the original run via gradient
# accumulation. micro_batch=1 is the only safe per-step size at long context.
EFFECTIVE_BATCH = 8
B0_MICRO_BATCH = 2      # single forward pass
NOVEL_MICRO_BATCH = 1   # three forward views (full / rationale / complement)

# Separate output + tracking so the 512-token run is untouched.
OUTPUT_DIR = Path("outputs/boolq_full")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
MLFLOW_EXPERIMENT = "faithful-explanations-boolq-full"

NOVEL_CONFIG_PATH = Path("outputs/pilot_sweep_results.json")


def load_novel_config() -> dict:
    """Load best hyperparameters from the pilot sweep (same as main run)."""
    if NOVEL_CONFIG_PATH.exists():
        with open(NOVEL_CONFIG_PATH) as f:
            data = json.load(f)
        best = data.get("best", {})
        return {
            "lambda_s": best.get("lambda_s", 1.0),
            "lambda_c": best.get("lambda_c", 1.0),
            "lambda_r": 0.5,
            "lambda_k": 0.1,
            "target_ratio": best.get("target_ratio", 0.4),
        }
    return {"lambda_s": 1.0, "lambda_c": 1.0, "lambda_r": 0.5, "lambda_k": 0.1, "target_ratio": 0.4}


def build_model(method: str, num_labels: int) -> torch.nn.Module:
    """Instantiate B0 or Novel on the Qwen backbone (LoRA)."""
    model_name = get_model_name(BACKBONE)
    if method == "b0":
        return VanillaClassifier(model_name, num_labels, use_lora=True)
    elif method == "novel":
        return FaithfulClassifier(model_name, num_labels, use_lora=True, **load_novel_config())
    raise ValueError(f"This script only runs b0 or novel, got: {method}")


def run_single(method: str, max_length: int, num_epochs: int = NUM_EPOCHS) -> dict:
    """Train + quick-eval one full-passage BoolQ/Qwen cell."""
    set_seed(SEED)
    device = get_device()
    num_labels = NUM_LABELS[DATASET]

    micro_batch = NOVEL_MICRO_BATCH if method == "novel" else B0_MICRO_BATCH
    accum_steps = max(1, EFFECTIVE_BATCH // micro_batch)

    run_name = f"{method}_{BACKBONE}_{DATASET}_full{max_length}_s{SEED}"
    print(f"\n{'='*64}\n  {run_name}")
    print(f"  max_length={max_length}  micro_batch={micro_batch}  "
          f"accum_steps={accum_steps}  (effective batch {micro_batch * accum_steps})")
    print(f"{'='*64}")

    data = DATASET_LOADERS[DATASET]()
    tokenizer = AutoTokenizer.from_pretrained(get_model_name(BACKBONE))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = EraserDataset(data["train"], tokenizer, max_length=max_length)
    val_ds = EraserDataset(data["val"], tokenizer, max_length=max_length)
    train_loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=micro_batch, num_workers=0)

    model = build_model(method, num_labels)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    t0 = time.time()
    with mlflow.start_run(run_name=run_name, tags={
        "phase": "boolq_full", "method": method, "dataset": DATASET,
        "backbone": BACKBONE, "seed": str(SEED),
    }):
        mlflow.log_params({
            "method": method, "dataset": DATASET, "backbone": BACKBONE,
            "seed": SEED, "num_epochs": num_epochs, "lr": LR,
            "max_length": max_length, "micro_batch": micro_batch,
            "accum_steps": accum_steps, "effective_batch": micro_batch * accum_steps,
        })

        result = train(
            model, train_loader, val_loader,
            num_epochs=num_epochs, lr=LR, device=device,
            patience=PATIENCE, checkpoint_dir=str(CHECKPOINT_DIR),
            run_name=run_name, accum_steps=accum_steps,
        )

        wall_time = time.time() - t0
        mlflow.log_metric("wall_time_s", wall_time)
        mlflow.log_metric("best_val_acc", result["best_val_acc"])

        model.eval()
        metrics = compute_faithfulness_metrics(model, val_loader, device)
        mlflow.log_metric("val_sufficiency", metrics.sufficiency)
        mlflow.log_metric("val_comprehensiveness", metrics.comprehensiveness)
        mlflow.log_metric("val_token_f1", metrics.token_f1)

        ckpt_path = CHECKPOINT_DIR / f"{run_name}_best.pt"
        torch.save(model.state_dict(), ckpt_path)
        mlflow.log_artifact(str(ckpt_path))

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s — val_acc={result['best_val_acc']:.4f}, "
          f"suff={metrics.sufficiency:.4f}, comp={metrics.comprehensiveness:.4f}")

    return {
        "run_name": run_name,
        "max_length": max_length,
        "val_acc": result["best_val_acc"],
        "val_sufficiency": metrics.sufficiency,
        "val_comprehensiveness": metrics.comprehensiveness,
        "wall_time_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["b0", "novel"], help="Single cell to run")
    parser.add_argument("--all", action="store_true", help="Run both b0 and novel")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    args = parser.parse_args()

    methods = ["b0", "novel"] if args.all else ([args.method] if args.method else None)
    if not methods:
        parser.error("Provide --method {b0,novel} or --all")

    results = [run_single(m, args.max_length, args.epochs) for m in methods]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n{len(results)} cell(s) complete. Saved to {out_path}")


if __name__ == "__main__":
    main()
