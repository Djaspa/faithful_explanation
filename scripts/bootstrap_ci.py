"""Bootstrap CIs for accuracy / sufficiency / comprehensiveness on all 24 models.

Per-example scores collected (3 forward passes per batch: full + rationale-only + complement).
Skips AOPC (already reported). Writes outputs/bootstrap_ci.json with mean + [2.5, 97.5]
percentile CI via 1000x nonparametric bootstrap.

Resumable: skips checkpoints already in results JSON.
"""
import json
import os
import sys
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS
from src.data.tokenization import EraserDataset
from src.evaluation.metrics import _get_rationale, _mask_input
from src.models.backbone_factory import get_model_name, is_decoder_only
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.baselines.b1_supervised_rationale import SupervisedRationale
from src.models.baselines.b2_fresh_lite import FreshLite
from src.models.novel_method import FaithfulClassifier
from src.utils.seed import set_seed

set_seed(42)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

CKPT_DIR = Path("outputs/checkpoints")
OUT_FILE = Path("outputs/bootstrap_ci.json")
MAX_LENGTH = 512
BATCH_SIZE = 8
B_BOOTSTRAP = 1000
BOOT_SEED = 42


def load_model(name, dataset_name):
    num_labels = NUM_LABELS[dataset_name]
    bb = "qwen" if "qwen" in name else "roberta"
    model_name = get_model_name(bb)
    use_lora = is_decoder_only(bb)

    if "b0" in name:
        model = VanillaClassifier(model_name, num_labels, use_lora=use_lora)
    elif "b1" in name:
        model = SupervisedRationale(model_name, num_labels, use_lora=use_lora)
    elif "b2" in name:
        model = FreshLite(model_name, num_labels, use_lora=use_lora)
    elif "novel" in name:
        model = FaithfulClassifier(model_name, num_labels, use_lora=use_lora)
    else:
        return None

    state = torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    return model


@torch.no_grad()
def collect_per_example(model, loader):
    """Return (correct, suff, comp) arrays of length N."""
    model.eval()
    all_correct, all_suff, all_comp = [], [], []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        input_ids = b["input_ids"]
        attn = b["attention_mask"]
        labels = b["labels"]

        out_full = model(input_ids=input_ids, attention_mask=attn)
        probs_full = F.softmax(out_full["logits"], dim=-1)
        preds = probs_full.argmax(dim=-1)
        prob_full = probs_full.gather(1, preds.unsqueeze(1)).squeeze(1)

        rat = _get_rationale(model, input_ids, attn, b)

        rat_ids, rat_attn = _mask_input(input_ids, attn, rat)
        prob_rat = F.softmax(model(input_ids=rat_ids, attention_mask=rat_attn)["logits"], dim=-1)
        prob_rat = prob_rat.gather(1, preds.unsqueeze(1)).squeeze(1)

        comp_mask = (~rat) & attn.bool()
        comp_ids, comp_attn = _mask_input(input_ids, attn, comp_mask)
        prob_comp = F.softmax(model(input_ids=comp_ids, attention_mask=comp_attn)["logits"], dim=-1)
        prob_comp = prob_comp.gather(1, preds.unsqueeze(1)).squeeze(1)

        all_correct.extend((preds == labels).cpu().tolist())
        all_suff.extend((prob_full - prob_rat).cpu().tolist())
        all_comp.extend((prob_full - prob_comp).cpu().tolist())

    return np.array(all_correct, dtype=float), np.array(all_suff), np.array(all_comp)


def bootstrap_mean_ci(x, B=B_BOOTSTRAP, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    means = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        means[i] = x[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


def main():
    # Load existing
    if OUT_FILE.exists():
        results = json.loads(OUT_FILE.read_text())
    else:
        results = []
    done = {r["run_name"] for r in results}

    # Preload loaders
    loaders = {}
    for ds_name in ["movies", "boolq"]:
        data = DATASET_LOADERS[ds_name]()
        test = data["test"]
        if ds_name == "boolq":
            import random
            random.seed(42)
            test = random.sample(test, min(500, len(test)))
        loaders[ds_name] = {}
        for bb in ["roberta", "qwen"]:
            tok = AutoTokenizer.from_pretrained(get_model_name(bb))
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            ds = EraserDataset(test, tok, max_length=MAX_LENGTH)
            loaders[ds_name][bb] = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)

    ckpts = sorted(CKPT_DIR.glob("*.pt"))
    total = len(ckpts)

    for i, ckpt in enumerate(ckpts):
        name = ckpt.stem.lower()
        if name in done:
            print(f"[{i+1}/{total}] SKIP {name}")
            continue
        if "movies" in name:
            ds_name = "movies"
        elif "boolq" in name:
            ds_name = "boolq"
        else:
            continue
        bb = "qwen" if "qwen" in name else "roberta"

        print(f"[{i+1}/{total}] {name}...", end=" ", flush=True)
        t0 = time.time()
        try:
            model = load_model(name, ds_name)
            if model is None:
                print("SKIP")
                continue
            model = model.to(device)
            correct, suff, comp = collect_per_example(model, loaders[ds_name][bb])
            r = {
                "run_name": name,
                "dataset": ds_name,
                "backbone": bb,
                "accuracy": bootstrap_mean_ci(correct),
                "sufficiency": bootstrap_mean_ci(suff),
                "comprehensiveness": bootstrap_mean_ci(comp),
            }
            results.append(r)
            done.add(name)
            OUT_FILE.write_text(json.dumps(results, indent=2))
            elapsed = time.time() - t0
            print(f"done {elapsed:.0f}s | "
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
