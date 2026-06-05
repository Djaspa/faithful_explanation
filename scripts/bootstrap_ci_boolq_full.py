"""Bootstrap CIs for the BoolQ full-passage rerun (Qwen-only, untruncated).

Counterpart to scripts/bootstrap_ci.py scoped to the full-passage checkpoints
in outputs/boolq_full/checkpoints. Reuses the same per-example collection and
1000x nonparametric bootstrap, so CIs are directly comparable to the 512-token
numbers in outputs/bootstrap_ci.json. Writes a SEPARATE file
(outputs/boolq_full/bootstrap_ci.json) to keep the original run intact.

max_length is auto-detected from each run name (..._full{N}_...).
Test set subsampled to 500 (seed 42), matching the report's BoolQ CI protocol.

Usage:
    PYTHONPATH=. uv run python scripts/bootstrap_ci_boolq_full.py
"""
import json
import os
import re
import sys
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS
from src.data.tokenization import EraserDataset
from src.models.backbone_factory import get_model_name
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.novel_method import FaithfulClassifier
from src.utils.seed import set_seed

# Reuse the exact estimators from the original CI script for comparability.
from scripts.bootstrap_ci import bootstrap_mean_ci, collect_per_example

set_seed(42)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

DATASET = "boolq"
BACKBONE = "qwen"
CKPT_DIR = Path("outputs/boolq_full/checkpoints")
OUT_FILE = Path("outputs/boolq_full/bootstrap_ci.json")
DEFAULT_MAX_LENGTH = 2048
BATCH_SIZE = 2
N_TEST = 500


def detect_max_length(name: str, fallback: int) -> int:
    m = re.search(r"full(\d+)", name.lower())
    return int(m.group(1)) if m else fallback


def load_model(name: str):
    num_labels = NUM_LABELS[DATASET]
    model_name = get_model_name(BACKBONE)
    if "b0" in name:
        model = VanillaClassifier(model_name, num_labels, use_lora=True)
    elif "novel" in name:
        model = FaithfulClassifier(model_name, num_labels, use_lora=True)
    else:
        return None
    state = torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    return model


def main():
    if OUT_FILE.exists():
        results = json.loads(OUT_FILE.read_text())
    else:
        results = []
    done = {r["run_name"] for r in results}

    data = DATASET_LOADERS[DATASET]()
    import random
    random.seed(42)
    test = random.sample(data["test"], min(N_TEST, len(data["test"])))

    tok = AutoTokenizer.from_pretrained(get_model_name(BACKBONE))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ckpts = sorted(CKPT_DIR.glob(f"*{DATASET}*.pt"))
    if not ckpts:
        print(f"No checkpoints found in {CKPT_DIR}")
        return

    for i, ckpt in enumerate(ckpts):
        name = ckpt.stem.lower()
        if name in done:
            print(f"[{i+1}/{len(ckpts)}] SKIP {name}")
            continue

        max_length = detect_max_length(name, DEFAULT_MAX_LENGTH)
        ds = EraserDataset(test, tok, max_length=max_length)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)

        print(f"[{i+1}/{len(ckpts)}] {name} (max_length={max_length})...", end=" ", flush=True)
        t0 = time.time()
        try:
            model = load_model(name)
            if model is None:
                print("SKIP (unknown type)")
                continue
            model = model.to(device)
            correct, suff, comp = collect_per_example(model, loader)
            r = {
                "run_name": name,
                "dataset": DATASET,
                "backbone": BACKBONE,
                "max_length": max_length,
                "accuracy": bootstrap_mean_ci(correct),
                "sufficiency": bootstrap_mean_ci(suff),
                "comprehensiveness": bootstrap_mean_ci(comp),
            }
            results.append(r)
            done.add(name)
            OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
            OUT_FILE.write_text(json.dumps(results, indent=2))
            print(f"done {time.time()-t0:.0f}s | "
                  f"acc={r['accuracy']['mean']:.3f}[{r['accuracy']['ci_lo']:.3f},{r['accuracy']['ci_hi']:.3f}] "
                  f"suff={r['sufficiency']['mean']:.3f}[{r['sufficiency']['ci_lo']:.3f},{r['sufficiency']['ci_hi']:.3f}] "
                  f"comp={r['comprehensiveness']['mean']:.3f}[{r['comprehensiveness']['ci_lo']:.3f},{r['comprehensiveness']['ci_hi']:.3f}]",
                  flush=True)
            del model
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ERROR: {e}")

    print(f"\nDone. {len(results)} results in {OUT_FILE}")


if __name__ == "__main__":
    main()
