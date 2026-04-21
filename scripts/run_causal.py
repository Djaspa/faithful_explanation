"""Run causal intervention tests on Movies/RoBERTa models (seed 42).

Runs 3 tests per model: early answering probe, input reduction, rationale intervention.
Results saved incrementally to outputs/causal_results.json.
"""
import json
import os
import sys
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import torch
from pathlib import Path
from dataclasses import asdict
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS
from src.data.tokenization import EraserDataset
from src.evaluation.causal import run_all_causal_tests
from src.models.backbone_factory import get_model_name
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.baselines.b1_supervised_rationale import SupervisedRationale
from src.models.baselines.b2_fresh_lite import FreshLite
from src.models.novel_method import FaithfulClassifier
from src.utils.seed import set_seed

set_seed(42)

TARGET_MODELS = [
    "b0_roberta_movies_s42_best",
    "b1_roberta_movies_s42_best",
    "b2_roberta_movies_s42_best",
    "novel_roberta_movies_s42_best",
]

CKPT_DIR = Path("outputs/checkpoints")
OUT_FILE = Path("outputs/causal_results.json")
MAX_LENGTH = 512
BATCH_SIZE = 8


def load_model(name, ckpt_path):
    num_labels = NUM_LABELS["movies"]
    model_name = get_model_name("roberta")

    if "b0" in name:
        model = VanillaClassifier(model_name, num_labels)
    elif "b1" in name:
        model = SupervisedRationale(model_name, num_labels)
    elif "b2" in name:
        model = FreshLite(model_name, num_labels)
    elif "novel" in name:
        model = FaithfulClassifier(model_name, num_labels)
    else:
        return None

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    # Fix MPS placeholder bug
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    return model


def main():
    parser = argparse.ArgumentParser(description="Run causal intervention tests")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cpu")
    parser.add_argument("--max-examples", type=int, default=0,
                        help="Subsample test set (0 = use all)")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Load existing results
    if OUT_FILE.exists():
        results = json.loads(OUT_FILE.read_text())
    else:
        results = []
    done_names = {r["run_name"] for r in results}

    # Load Movies test data
    data = DATASET_LOADERS["movies"]()
    test_data = data["test"]
    if args.max_examples > 0 and len(test_data) > args.max_examples:
        import random
        random.seed(42)
        test_data = random.sample(test_data, args.max_examples)

    tok = AutoTokenizer.from_pretrained(get_model_name("roberta"))
    ds = EraserDataset(test_data, tok, max_length=MAX_LENGTH)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)
    print(f"Test set: {len(test_data)} examples")

    for i, name in enumerate(TARGET_MODELS):
        if name in done_names:
            print(f"[{i+1}/{len(TARGET_MODELS)}] SKIP {name} (already done)")
            continue

        ckpt_path = CKPT_DIR / f"{name}.pt"
        if not ckpt_path.exists():
            print(f"[{i+1}/{len(TARGET_MODELS)}] SKIP {name} (checkpoint not found)")
            continue

        print(f"[{i+1}/{len(TARGET_MODELS)}] {name}...", flush=True)
        t0 = time.time()

        try:
            model = load_model(name, ckpt_path)
            if model is None:
                print("  SKIP (unknown model type)")
                continue
            model = model.to(device)

            causal = run_all_causal_tests(model, loader, device)
            result = asdict(causal)
            result["run_name"] = name

            results.append(result)
            done_names.add(name)
            OUT_FILE.write_text(json.dumps(results, indent=2))

            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.0f}s", flush=True)
            print(f"    EA stability: {causal.early_answering_stability:.3f} "
                  f"(25%={causal.early_answering_by_length[0.25]:.3f}, "
                  f"50%={causal.early_answering_by_length[0.50]:.3f}, "
                  f"75%={causal.early_answering_by_length[0.75]:.3f})", flush=True)
            print(f"    Input reduction: steps={causal.input_reduction_avg_steps:.1f}, "
                  f"flip_rate={causal.input_reduction_flip_rate:.3f}", flush=True)
            print(f"    Rationale intervention: flip_rate={causal.intervention_flip_rate:.3f}, "
                  f"prob_drop={causal.intervention_avg_prob_drop:.3f}", flush=True)

            del model
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}", flush=True)
            traceback.print_exc()

    print(f"\nAll done! {len(results)} results in {OUT_FILE}")


if __name__ == "__main__":
    main()
