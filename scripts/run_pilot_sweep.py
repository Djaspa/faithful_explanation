"""Phase 5: Pilot hyperparameter sweep — 5 configs on MovieReviews/RoBERTa-base.

Selection rule: best val sufficiency subject to val_acc >= B0_val_acc - 0.02.
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time

import mlflow
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.movies import load_movies
from src.data.tokenization import EraserDataset
from src.evaluation.sufficiency import compute_sufficiency
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.novel_method import FaithfulClassifier
from src.training.loop import train
from src.utils.device import get_device
from src.utils.seed import set_seed

# ── Config ──────────────────────────────────────────────────────────────
PILOT_CONFIGS = [
    {"lambda_s": 0.5, "lambda_c": 0.5, "target_ratio": 0.25, "lr": 2e-5, "tag": "baseline_config"},
    {"lambda_s": 1.0, "lambda_c": 0.5, "target_ratio": 0.25, "lr": 2e-5, "tag": "suff_heavy"},
    {"lambda_s": 0.5, "lambda_c": 1.0, "target_ratio": 0.25, "lr": 2e-5, "tag": "comp_heavy"},
    {"lambda_s": 1.0, "lambda_c": 1.0, "target_ratio": 0.15, "lr": 2e-5, "tag": "balanced_short"},
    {"lambda_s": 1.0, "lambda_c": 1.0, "target_ratio": 0.40, "lr": 2e-5, "tag": "balanced_long"},
]

SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 8
NUM_EPOCHS = 5
PATIENCE = 3
MODEL_NAME = "roberta-base"
NUM_LABELS = 2
LAMBDA_R = 0.5  # sparsity (fixed across sweep)
LAMBDA_K = 0.1  # contiguity (fixed across sweep)


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────
    data = load_movies()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = EraserDataset(data["train"], tokenizer, max_length=MAX_LENGTH)
    val_ds = EraserDataset(data["val"], tokenizer, max_length=MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)

    # ── B0 baseline accuracy (for parity gate) ─────────────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("faithful-explanations")

    print("\n=== Training B0 baseline for accuracy gate ===")
    set_seed(SEED)
    b0 = VanillaClassifier(MODEL_NAME, NUM_LABELS)
    with mlflow.start_run(run_name="pilot_b0_baseline", tags={"phase": "pilot"}):
        b0_result = train(
            b0, train_loader, val_loader,
            num_epochs=NUM_EPOCHS, lr=2e-5, device=device, patience=PATIENCE,
        )
        b0_val_acc = b0_result["best_val_acc"]
        mlflow.log_metric("best_val_acc", b0_val_acc)
    print(f"B0 val_acc = {b0_val_acc:.4f} (gate: >= {b0_val_acc - 0.02:.4f})")

    # ── Pilot sweep ─────────────────────────────────────────────────────
    results = []
    for i, cfg in enumerate(PILOT_CONFIGS):
        tag = cfg["tag"]
        print(f"\n=== Pilot {i+1}/5: {tag} ===")
        set_seed(SEED)

        model = FaithfulClassifier(
            MODEL_NAME, NUM_LABELS,
            lambda_s=cfg["lambda_s"],
            lambda_c=cfg["lambda_c"],
            lambda_r=LAMBDA_R,
            lambda_k=LAMBDA_K,
            target_ratio=cfg["target_ratio"],
        )

        with mlflow.start_run(run_name=f"pilot_{tag}", tags={"phase": "pilot", "config": tag}):
            mlflow.log_params({
                "lambda_s": cfg["lambda_s"],
                "lambda_c": cfg["lambda_c"],
                "lambda_r": LAMBDA_R,
                "lambda_k": LAMBDA_K,
                "target_ratio": cfg["target_ratio"],
                "lr": cfg["lr"],
                "seed": SEED,
            })

            t0 = time.time()
            train_result = train(
                model, train_loader, val_loader,
                num_epochs=NUM_EPOCHS, lr=cfg["lr"], device=device, patience=PATIENCE,
            )
            wall_time = time.time() - t0

            # Compute sufficiency on val set
            model.eval()
            suff = compute_sufficiency(model, val_loader, device)
            val_acc = train_result["best_val_acc"]

            mlflow.log_metric("best_val_acc", val_acc)
            mlflow.log_metric("val_sufficiency", suff)
            mlflow.log_metric("wall_time_s", wall_time)

            passes_gate = val_acc >= (b0_val_acc - 0.02)
            entry = {
                "config": tag,
                "val_acc": val_acc,
                "val_sufficiency": suff,
                "passes_gate": passes_gate,
                "wall_time_s": round(wall_time, 1),
                **{k: v for k, v in cfg.items() if k != "tag"},
            }
            results.append(entry)
            print(f"  val_acc={val_acc:.4f}  suff={suff:.4f}  gate={'PASS' if passes_gate else 'FAIL'}  ({wall_time:.0f}s)")

    # ── Selection ───────────────────────────────────────────────────────
    passing = [r for r in results if r["passes_gate"]]
    if passing:
        best = min(passing, key=lambda r: r["val_sufficiency"])  # lower suff = better
        print(f"\n=== BEST CONFIG: {best['config']} (suff={best['val_sufficiency']:.4f}, acc={best['val_acc']:.4f}) ===")
    else:
        # Fallback
        best = min(results, key=lambda r: r["val_sufficiency"])
        print(f"\n=== NO CONFIG PASSED GATE. Fallback: {best['config']} ===")

    # Save results
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/pilot_sweep_results.json", "w") as f:
        json.dump({"b0_val_acc": b0_val_acc, "results": results, "best": best}, f, indent=2)

    print("\nResults saved to outputs/pilot_sweep_results.json")


if __name__ == "__main__":
    main()
