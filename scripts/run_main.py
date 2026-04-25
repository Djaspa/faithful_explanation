"""Phase 6: Main training runs orchestrator.

Usage:
    PYTHONPATH=. uv run python scripts/run_main.py --dataset movies --method b0 --backbone roberta --seed 42
    PYTHONPATH=. uv run python scripts/run_main.py --dataset movies --method novel --backbone roberta --seed 42
    PYTHONPATH=. uv run python scripts/run_main.py --all-local   # run all local cells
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
from src.models.backbone_factory import get_model_name, is_decoder_only
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.baselines.b1_supervised_rationale import SupervisedRationale
from src.models.baselines.b2_fresh_lite import FreshLite
from src.models.novel_method import FaithfulClassifier
from src.training.loop import train
from src.utils.device import get_device
from src.utils.seed import set_seed

# ── Defaults ────────────────────────────────────────────────────────────
MAX_LENGTH = 512
BATCH_SIZE = 8
NUM_EPOCHS = 5
PATIENCE = 3
LR = 2e-5
CHECKPOINT_DIR = Path("outputs/checkpoints")

# Best pilot config — will be populated after Phase 5
NOVEL_CONFIG_PATH = Path("outputs/pilot_sweep_results.json")


def load_novel_config() -> dict:
    """Load best hyperparameters from pilot sweep."""
    if NOVEL_CONFIG_PATH.exists():
        with open(NOVEL_CONFIG_PATH) as f:
            data = json.load(f)
        best = data.get("best", {})
        return {
            "lambda_s": best.get("lambda_s", 1.0),
            "lambda_c": best.get("lambda_c", 1.0),
            "lambda_r": 0.5,
            "lambda_k": 0.1,
            "target_ratio": best.get("target_ratio", 0.2),
        }
    # Fallback
    return {"lambda_s": 0.5, "lambda_c": 0.5, "lambda_r": 0.5, "lambda_k": 0.1, "target_ratio": 0.2}


def build_model(method: str, backbone: str, num_labels: int) -> torch.nn.Module:
    """Instantiate model by method name and backbone."""
    model_name = get_model_name(backbone)
    use_lora = is_decoder_only(backbone)

    if method == "b0":
        return VanillaClassifier(model_name, num_labels, use_lora=use_lora)
    elif method == "b1":
        return SupervisedRationale(model_name, num_labels, use_lora=use_lora)
    elif method == "b2":
        return FreshLite(model_name, num_labels, use_lora=use_lora)
    elif method == "novel":
        cfg = load_novel_config()
        return FaithfulClassifier(model_name, num_labels, use_lora=use_lora, **cfg)
    else:
        raise ValueError(f"Unknown method: {method}")


def run_single(
    dataset: str,
    method: str,
    backbone: str,
    seed: int,
    num_epochs: int = NUM_EPOCHS,
) -> dict:
    """Run a single training + evaluation cell."""
    set_seed(seed)
    device = get_device()
    num_labels = NUM_LABELS[dataset]

    run_name = f"{method}_{backbone}_{dataset}_s{seed}"
    print(f"\n{'='*60}")
    print(f"  {run_name}")
    print(f"{'='*60}")

    # Data
    loader_fn = DATASET_LOADERS[dataset]
    kwargs = {"subsample_train": 0.5} if dataset == "esnli" else {}
    data = loader_fn(**kwargs)

    tokenizer = AutoTokenizer.from_pretrained(get_model_name(backbone))
    # Decoder-only models (Qwen) often lack a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = EraserDataset(data["train"], tokenizer, max_length=MAX_LENGTH)
    val_ds = EraserDataset(data["val"], tokenizer, max_length=MAX_LENGTH)

    # Reduce batch size for memory-heavy combos (novel + decoder-only = 3 fwd passes)
    bs = BATCH_SIZE
    if method == "novel" and is_decoder_only(backbone):
        bs = max(2, BATCH_SIZE // 2)
        print(f"  [OOM guard] Reducing batch size to {bs} for {method}+{backbone}")

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, num_workers=0)

    # Model
    model = build_model(method, backbone, num_labels)

    # Training
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    forward_kwargs = {}
    if method == "b2":
        # FRESH-lite: train support first, then predict
        print("  [B2] Training support model...")
        forward_kwargs = {"phase": "support"}

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("faithful-explanations")

    t0 = time.time()
    with mlflow.start_run(run_name=run_name, tags={"phase": "main", "method": method, "dataset": dataset, "backbone": backbone, "seed": str(seed)}):
        mlflow.log_params({
            "method": method, "dataset": dataset, "backbone": backbone,
            "seed": seed, "num_epochs": num_epochs, "lr": LR,
            "batch_size": bs, "max_length": MAX_LENGTH,
        })

        result = train(
            model, train_loader, val_loader,
            num_epochs=num_epochs, lr=LR, device=device,
            patience=PATIENCE, checkpoint_dir=str(CHECKPOINT_DIR),
            run_name=run_name, forward_kwargs=forward_kwargs,
        )

        if method == "b2":
            # Phase 2: predict (fresh optimizer for predictor phase)
            print("  [B2] Training predictor...")
            result2 = train(
                model, train_loader, val_loader,
                num_epochs=num_epochs, lr=LR, device=device,
                patience=PATIENCE, checkpoint_dir=str(CHECKPOINT_DIR),
                run_name=run_name, forward_kwargs={"phase": "predict"},
            )
            result["best_val_acc"] = result2["best_val_acc"]

        wall_time = time.time() - t0
        mlflow.log_metric("wall_time_s", wall_time)
        mlflow.log_metric("best_val_acc", result["best_val_acc"])

        # Quick eval metrics on val
        model.eval()
        metrics = compute_faithfulness_metrics(model, val_loader, device)
        mlflow.log_metric("val_sufficiency", metrics.sufficiency)
        mlflow.log_metric("val_comprehensiveness", metrics.comprehensiveness)
        mlflow.log_metric("val_token_f1", metrics.token_f1)

        # Save checkpoint
        ckpt_path = CHECKPOINT_DIR / f"{run_name}_best.pt"
        torch.save(model.state_dict(), ckpt_path)
        mlflow.log_artifact(str(ckpt_path))

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s — val_acc={result['best_val_acc']:.4f}, suff={metrics.sufficiency:.4f}")

    return {
        "run_name": run_name,
        "val_acc": result["best_val_acc"],
        "val_sufficiency": metrics.sufficiency,
        "val_comprehensiveness": metrics.comprehensiveness,
        "wall_time_s": elapsed,
    }


# ── Local run matrix ────────────────────────────────────────────────────

LOCAL_CELLS = [
    # Phase 6a: MovieReviews/RoBERTa (2 seeds)
    *[{"dataset": "movies", "method": m, "backbone": "roberta", "seed": s}
      for m in ["b0", "b1", "b2", "novel"] for s in [42, 1337]],
    # Phase 6a: MovieReviews/Qwen (2 seeds)
    *[{"dataset": "movies", "method": m, "backbone": "qwen", "seed": s}
      for m in ["b0", "b1", "b2", "novel"] for s in [42, 1337]],
    # Phase 6b: BoolQ/RoBERTa (1 seed)
    *[{"dataset": "boolq", "method": m, "backbone": "roberta", "seed": 42}
      for m in ["b0", "b1", "b2", "novel"]],
    # Phase 6b: BoolQ/Qwen (1 seed)
    *[{"dataset": "boolq", "method": m, "backbone": "qwen", "seed": 42}
      for m in ["b0", "b1", "b2", "novel"]],
]

ABLATION_CELLS = [
    # Phase 6d: Ablation on MovieReviews/RoBERTa seed 42
    # These need custom novel configs — handled in a separate script
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--method", type=str)
    parser.add_argument("--backbone", type=str, default="roberta")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--all-local", action="store_true", help="Run all local cells sequentially")
    parser.add_argument("--skip", type=int, default=0, help="Skip first N cells (for resuming)")
    args = parser.parse_args()

    if args.all_local:
        results = []
        for i, cell in enumerate(LOCAL_CELLS):
            if i < args.skip:
                print(f"  Skipping cell {i}: {cell['dataset']}_{cell['method']}_{cell['backbone']}_s{cell['seed']}")
                continue
            r = run_single(**cell, num_epochs=args.epochs)
            results.append(r)

        os.makedirs("outputs", exist_ok=True)
        with open("outputs/main_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nAll {len(results)} runs complete. Saved to outputs/main_results.json")
    else:
        if not args.dataset or not args.method:
            parser.error("Provide --dataset and --method, or use --all-local")
        run_single(args.dataset, args.method, args.backbone, args.seed, args.epochs)


if __name__ == "__main__":
    main()
