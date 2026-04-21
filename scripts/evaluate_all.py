"""Phase 7: Evaluate all trained models across all metrics.

Loads checkpoints from MLflow, computes faithfulness metrics + causal tests,
saves results to outputs/metrics.parquet.
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS
from src.data.tokenization import EraserDataset
from src.evaluation.causal import run_all_causal_tests
from src.evaluation.metrics import compute_faithfulness_metrics
from src.utils.device import get_device
from src.utils.seed import set_seed

MAX_LENGTH = 512
BATCH_SIZE = 8
BOOTSTRAP_RESAMPLES = 1000


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    run_causal: bool = True,
) -> dict:
    """Run full evaluation suite on a model."""
    # Materialize all buffers before moving to device (fixes MPS placeholder bug)
    for _name, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    model = model.to(device)

    # Faithfulness metrics
    metrics = compute_faithfulness_metrics(model, test_loader, device)
    result = asdict(metrics)

    # Causal tests
    if run_causal:
        causal = run_all_causal_tests(model, test_loader, device)
        result["early_answering_stability"] = causal.early_answering_stability
        result["early_answering_by_length"] = causal.early_answering_by_length
        result["input_reduction_avg_steps"] = causal.input_reduction_avg_steps
        result["input_reduction_flip_rate"] = causal.input_reduction_flip_rate
        result["intervention_flip_rate"] = causal.intervention_flip_rate
        result["intervention_avg_prob_drop"] = causal.intervention_avg_prob_drop

    return result


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/checkpoints",
                        help="Directory with model checkpoints")
    parser.add_argument("--datasets", nargs="+", default=["movies", "boolq"],
                        help="Datasets to evaluate on")
    parser.add_argument("--output", type=str, default="outputs/metrics.parquet")
    parser.add_argument("--no-causal", action="store_true", help="Skip causal tests")
    parser.add_argument("--max-test-examples", type=int, default=0,
                        help="Max test examples per dataset (0=all)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use (auto/mps/cpu)")
    args = parser.parse_args()

    if args.device == "auto":
        device = get_device()
    else:
        import torch as _torch
        device = _torch.device(args.device)
    set_seed(42)

    os.makedirs("outputs", exist_ok=True)

    rows = []

    for dataset_name in args.datasets:
        print(f"\n=== Evaluating on {dataset_name} ===")

        # Load test data
        loader_fn = DATASET_LOADERS[dataset_name]
        if dataset_name == "esnli":
            data = loader_fn(subsample_train=0.5)
        else:
            data = loader_fn()

        # Build test loaders per backbone (need different tokenizers)
        tokenizers = {}
        test_loaders = {}
        for bb in ["roberta", "qwen"]:
            from src.models.backbone_factory import get_model_name
            tok = AutoTokenizer.from_pretrained(get_model_name(bb))
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tokenizers[bb] = tok
            test_data = data["test"]
            if args.max_test_examples > 0 and len(test_data) > args.max_test_examples:
                import random
                random.seed(42)
                test_data = random.sample(test_data, args.max_test_examples)
                if bb == "roberta":  # only print once
                    print(f"  Subsampled test set: {len(test_data)} examples", flush=True)
            ds = EraserDataset(test_data, tok, max_length=MAX_LENGTH)
            test_loaders[bb] = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)

        # Default for backward compat
        tokenizer = tokenizers["roberta"]
        test_ds = EraserDataset(data["test"], tokenizer, max_length=MAX_LENGTH)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0)

        # Find checkpoints
        ckpt_dir = Path(args.checkpoint_dir)
        import time as _time
        ckpt_list = sorted(ckpt_dir.glob(f"*{dataset_name}*.pt"))
        for ci, ckpt_path in enumerate(ckpt_list):
            run_name = ckpt_path.stem
            print(f"  [{ci+1}/{len(ckpt_list)}] Evaluating {run_name}...", flush=True)

            # Infer model type from filename
            # Convention: {method}_{backbone}_{dataset}_{seed}_best.pt
            # e.g. b0_roberta_movies_42_best.pt
            model = _load_model_from_checkpoint(ckpt_path, dataset_name)
            if model is None:
                print("    Skipping (could not load)", flush=True)
                continue

            # Use appropriate test loader based on backbone
            bb = "qwen" if "qwen" in run_name.lower() else "roberta"
            loader = test_loaders.get(bb, test_loader)

            t0 = _time.time()
            result = evaluate_model(
                model, loader, device, run_causal=not args.no_causal
            )
            elapsed = _time.time() - t0
            result["run_name"] = run_name
            result["dataset"] = dataset_name
            rows.append(result)
            print(f"    Done in {elapsed:.1f}s — acc={result['accuracy']:.4f} suff={result['sufficiency']:.4f} comp={result['comprehensiveness']:.4f}", flush=True)

    if rows:
        df = pd.DataFrame(rows)
        df.to_parquet(args.output, index=False)
        print(f"\nSaved {len(rows)} results to {args.output}")

        # Also save CSV for easy inspection
        csv_path = args.output.replace(".parquet", ".csv")
        df.to_csv(csv_path, index=False)
        print(f"Also saved to {csv_path}")
    else:
        print("No checkpoints found to evaluate.")


def _load_model_from_checkpoint(ckpt_path: Path, dataset_name: str):
    """Load a model from checkpoint, inferring architecture from filename."""
    from src.models.backbone_factory import get_model_name, is_decoder_only
    from src.models.baselines.b0_vanilla import VanillaClassifier
    from src.models.baselines.b1_supervised_rationale import SupervisedRationale
    from src.models.baselines.b2_fresh_lite import FreshLite
    from src.models.novel_method import FaithfulClassifier

    num_labels = NUM_LABELS[dataset_name]
    name = ckpt_path.stem.lower()

    # Infer backbone from filename
    if "qwen" in name:
        backbone = "qwen"
    else:
        backbone = "roberta"

    model_name = get_model_name(backbone)
    use_lora = is_decoder_only(backbone)

    try:
        if "b0" in name or "vanilla" in name:
            model = VanillaClassifier(model_name, num_labels, use_lora=use_lora)
        elif "b1" in name or "supervised" in name:
            model = SupervisedRationale(model_name, num_labels, use_lora=use_lora)
        elif "b2" in name or "fresh" in name:
            model = FreshLite(model_name, num_labels, use_lora=use_lora)
        elif "novel" in name or "faithful" in name:
            model = FaithfulClassifier(model_name, num_labels, use_lora=use_lora)
        else:
            print(f"    Unknown model type in {ckpt_path.name}")
            return None

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        return model
    except Exception as e:
        print(f"    Error loading {ckpt_path}: {e}")
        return None


if __name__ == "__main__":
    main()
