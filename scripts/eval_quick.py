"""Quick evaluation script that writes results incrementally to JSON."""
import json
import os
import sys
import time

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from pathlib import Path
from dataclasses import asdict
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
from src.utils.seed import set_seed

set_seed(42)
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

CKPT_DIR = Path("outputs/checkpoints")
OUT_FILE = Path("outputs/eval_results.json")
MAX_LENGTH = 512
BATCH_SIZE = 8

# Load existing results to skip already-done models
if OUT_FILE.exists():
    results = json.loads(OUT_FILE.read_text())
else:
    results = []
done_names = {r["run_name"] for r in results}


def load_model(name, ckpt_path, dataset_name):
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

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    # Fix MPS placeholder bug
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    return model


# Preload test data and tokenizers
datasets_cache = {}
loaders_cache = {}

for ds_name in ["movies", "boolq"]:
    data = DATASET_LOADERS[ds_name]()
    test_data = data["test"]

    # Subsample BoolQ for speed
    if ds_name == "boolq":
        import random
        random.seed(42)
        test_data = random.sample(test_data, min(500, len(test_data)))

    datasets_cache[ds_name] = test_data
    loaders_cache[ds_name] = {}

    for bb in ["roberta", "qwen"]:
        tok = AutoTokenizer.from_pretrained(get_model_name(bb))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ds = EraserDataset(test_data, tok, max_length=MAX_LENGTH)
        loaders_cache[ds_name][bb] = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)


# Evaluate all checkpoints
all_ckpts = sorted(CKPT_DIR.glob("*.pt"))
total = len(all_ckpts)

for i, ckpt_path in enumerate(all_ckpts):
    name = ckpt_path.stem.lower()

    if name in done_names:
        print(f"[{i+1}/{total}] SKIP {name} (already done)")
        continue

    # Determine dataset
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
        model = load_model(name, ckpt_path, ds_name)
        if model is None:
            print("SKIP (unknown)")
            continue

        model = model.to(device)
        loader = loaders_cache[ds_name][bb]
        metrics = compute_faithfulness_metrics(model, loader, device)
        result = asdict(metrics)
        result["run_name"] = name
        result["dataset"] = ds_name
        results.append(result)
        done_names.add(name)

        # Write incrementally
        OUT_FILE.write_text(json.dumps(results, indent=2))

        elapsed = time.time() - t0
        print(f"Done {elapsed:.0f}s | acc={result['accuracy']:.3f} suff={result['sufficiency']:.3f} comp={result['comprehensiveness']:.3f}", flush=True)

        # Free memory
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    except Exception as e:
        print(f"ERROR: {e}", flush=True)

print(f"\nAll done! {len(results)} results in {OUT_FILE}")
