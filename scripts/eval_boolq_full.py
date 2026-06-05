"""Evaluate the BoolQ full-passage rerun (Qwen-only, untruncated).

Mirror of scripts/evaluate_all.py scoped to the full-passage BoolQ checkpoints
produced by scripts/run_boolq_full.py. Reads from outputs/boolq_full/checkpoints
and writes to outputs/boolq_full/ so the original 512-token metrics are untouched.

Differences from evaluate_all.py:
  - Qwen backbone only (RoBERTa dropped from this experiment).
  - Long context: max_length auto-detected from the checkpoint filename
    (..._full{N}_...), overridable with --max-length.
  - Causal tests OFF by default: the causal implementation assumes an encoder
    with [CLS]/[SEP] tokens and does not support the decoder-only Qwen backbone
    (see notes/experiment-report.md §5.4 / §8.3).
  - Test set subsampled to 500 (seed 42) by default, matching the BoolQ
    bootstrap-CI protocol in the report.

Usage:
    PYTHONPATH=. uv run python scripts/eval_boolq_full.py
    PYTHONPATH=. uv run python scripts/eval_boolq_full.py --max-length 4096 --max-test-examples 0
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import re
import sys
import time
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
from src.models.backbone_factory import get_model_name
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.novel_method import FaithfulClassifier
from src.utils.device import get_device
from src.utils.seed import set_seed

DATASET = "boolq"
BACKBONE = "qwen"
DEFAULT_MAX_LENGTH = 2048
BATCH_SIZE = 2
CHECKPOINT_DIR = Path("outputs/boolq_full/checkpoints")
OUTPUT = Path("outputs/boolq_full/metrics.parquet")


def detect_max_length(name: str, fallback: int) -> int:
    """Parse the max_length encoded in a run name like ..._full2048_s42."""
    m = re.search(r"full(\d+)", name.lower())
    return int(m.group(1)) if m else fallback


def load_model(ckpt_path: Path, num_labels: int):
    """Load a B0 or Novel Qwen checkpoint by filename convention."""
    name = ckpt_path.stem.lower()
    model_name = get_model_name(BACKBONE)
    if "b0" in name or "vanilla" in name:
        model = VanillaClassifier(model_name, num_labels, use_lora=True)
    elif "novel" in name or "faithful" in name:
        model = FaithfulClassifier(model_name, num_labels, use_lora=True)
    else:
        print(f"    Unknown model type in {ckpt_path.name}")
        return None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    return model


def evaluate_model(model, test_loader, device, run_causal: bool) -> dict:
    """Faithfulness metrics (+ optional causal tests) on one model."""
    for _name, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    model = model.to(device)

    result = asdict(compute_faithfulness_metrics(model, test_loader, device))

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--output", type=str, default=str(OUTPUT))
    parser.add_argument("--max-length", type=int, default=0,
                        help="Override tokenizer max_length (0=auto-detect from filename)")
    parser.add_argument("--max-test-examples", type=int, default=500,
                        help="Max test examples (0=all). Default 500 matches the BoolQ CI protocol")
    parser.add_argument("--causal", action="store_true",
                        help="Run causal tests (unsupported on Qwen; off by default)")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device() if args.device == "auto" else torch.device(args.device)
    set_seed(42)
    num_labels = NUM_LABELS[DATASET]

    data = DATASET_LOADERS[DATASET]()
    test_data = data["test"]
    if args.max_test_examples > 0 and len(test_data) > args.max_test_examples:
        import random
        random.seed(42)
        test_data = random.sample(test_data, args.max_test_examples)
        print(f"Subsampled test set: {len(test_data)} examples", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(get_model_name(BACKBONE))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_list = sorted(ckpt_dir.glob(f"*{DATASET}*.pt"))
    if not ckpt_list:
        print(f"No checkpoints found in {ckpt_dir}")
        return

    rows = []
    for ci, ckpt_path in enumerate(ckpt_list):
        run_name = ckpt_path.stem
        max_length = args.max_length or detect_max_length(run_name, DEFAULT_MAX_LENGTH)
        print(f"  [{ci+1}/{len(ckpt_list)}] {run_name} (max_length={max_length})", flush=True)

        ds = EraserDataset(test_data, tokenizer, max_length=max_length)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)

        model = load_model(ckpt_path, num_labels)
        if model is None:
            continue

        t0 = time.time()
        result = evaluate_model(model, loader, device, run_causal=args.causal)
        result["run_name"] = run_name
        result["dataset"] = DATASET
        result["backbone"] = BACKBONE
        result["max_length"] = max_length
        rows.append(result)
        print(f"    Done in {time.time()-t0:.1f}s — acc={result['accuracy']:.4f} "
              f"suff={result['sufficiency']:.4f} comp={result['comprehensiveness']:.4f}", flush=True)

    if not rows:
        print("No checkpoints evaluated.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    df.to_csv(out_path.with_suffix(".csv"), index=False)
    print(f"\nSaved {len(rows)} results to {out_path} (+ .csv)")


if __name__ == "__main__":
    main()
