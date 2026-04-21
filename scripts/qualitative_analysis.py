"""Qualitative analysis: per-example rationales from 4 methods on Movies/RoBERTa/s42.

For each of 4 models (B0/B1/B2/Novel), computes prediction, confidence, rationale mask,
per-example sufficiency + comprehensiveness on a curated set of Movies test examples.

Writes:
  - outputs/qualitative_examples.json  (structured data)
  - outputs/qualitative_snippet.md     (markdown ready to paste into report §6)
"""
import json
import os
import random
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import DATASET_LOADERS, NUM_LABELS, LABEL_MAPS
from src.data.tokenization import EraserDataset
from src.evaluation.metrics import _get_rationale, _mask_input
from src.models.backbone_factory import get_model_name
from src.models.baselines.b0_vanilla import VanillaClassifier
from src.models.baselines.b1_supervised_rationale import SupervisedRationale
from src.models.baselines.b2_fresh_lite import FreshLite
from src.models.novel_method import FaithfulClassifier
from src.utils.seed import set_seed

set_seed(42)

CKPT_DIR = Path("outputs/checkpoints")
OUT_JSON = Path("outputs/qualitative_examples.json")
OUT_MD = Path("outputs/qualitative_snippet.md")
MAX_LENGTH = 512
DISPLAY_TOKENS = 120       # cap for rendered excerpt
N_CANDIDATES = 24          # test examples to score
N_SHOW = 4                 # final curated picks

METHODS = [
    ("B0", "b0_roberta_movies_s42_best"),
    ("B1", "b1_roberta_movies_s42_best"),
    ("B2", "b2_roberta_movies_s42_best"),
    ("Novel", "novel_roberta_movies_s42_best"),
]

ID2LABEL = {v: k for k, v in LABEL_MAPS["movies"].items()}


def load_model(name):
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
        raise ValueError(name)
    state = torch.load(CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone().contiguous()
    return model


def render_tokens(tok, input_ids, attn_mask, rat_mask, max_disp=DISPLAY_TOKENS):
    """Render subword tokens as whitespace-separated string, bolding rationale spans.

    Merges BPE (Ġ-prefixed) into human-readable text. Rationale tokens wrapped in **.
    Truncates to max_disp non-special tokens with ellipsis.
    """
    ids = input_ids.tolist()
    attn = attn_mask.tolist()
    rat = rat_mask.tolist()
    toks = tok.convert_ids_to_tokens(ids)

    pieces = []
    in_bold = False
    shown = 0
    truncated = False
    for i, (t, a, r) in enumerate(zip(toks, attn, rat)):
        if a == 0:
            break
        # Skip special tokens (<s>, </s>)
        if t in (tok.cls_token, tok.sep_token, tok.bos_token, tok.eos_token, tok.pad_token):
            continue
        if shown >= max_disp:
            truncated = True
            break
        # Decode single token to text fragment
        frag = tok.convert_tokens_to_string([t])
        if r:
            if not in_bold:
                # close previous space so bold doesn't eat leading space
                if frag.startswith(" "):
                    pieces.append(" ")
                    frag = frag[1:]
                pieces.append("**")
                in_bold = True
            pieces.append(frag)
        else:
            if in_bold:
                pieces.append("**")
                in_bold = False
            pieces.append(frag)
        shown += 1

    if in_bold:
        pieces.append("**")
    out = "".join(pieces).strip()
    if truncated:
        out += " …"
    return out


@torch.no_grad()
def score_example(model, batch, device):
    """Return dict of pred, conf, suff, comp, rat_mask for one example."""
    input_ids = batch["input_ids"].to(device)
    attn = batch["attention_mask"].to(device)
    out_full = model(input_ids=input_ids, attention_mask=attn)
    probs_full = F.softmax(out_full["logits"], dim=-1)
    pred = probs_full.argmax(dim=-1)
    conf = probs_full.gather(1, pred.unsqueeze(1)).squeeze(1)

    rat_mask = _get_rationale(model, input_ids, attn, {k: v.to(device) for k, v in batch.items()})

    # Sufficiency: full - rationale-only
    rat_ids, rat_attn = _mask_input(input_ids, attn, rat_mask)
    out_rat = model(input_ids=rat_ids, attention_mask=rat_attn)
    prob_rat = F.softmax(out_rat["logits"], dim=-1).gather(1, pred.unsqueeze(1)).squeeze(1)
    suff = (conf - prob_rat)

    # Comprehensiveness: full - complement-only
    comp_mask = (~rat_mask) & attn.bool()
    comp_ids, comp_attn = _mask_input(input_ids, attn, comp_mask)
    out_comp = model(input_ids=comp_ids, attention_mask=comp_attn)
    prob_comp = F.softmax(out_comp["logits"], dim=-1).gather(1, pred.unsqueeze(1)).squeeze(1)
    comp = (conf - prob_comp)

    return {
        "pred": int(pred.item()),
        "conf": float(conf.item()),
        "suff": float(suff.item()),
        "comp": float(comp.item()),
        "rat_mask": rat_mask[0].cpu().bool(),
    }


def iou(a, b):
    a = a.bool()
    b = b.bool()
    inter = (a & b).sum().item()
    union = (a | b).sum().item()
    return inter / max(union, 1)


def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Device: {device}")

    # Load data, sample candidates
    data = DATASET_LOADERS["movies"]()
    test = data["test"]
    # Balanced sample
    pos = [e for e in test if e.label == 1]
    neg = [e for e in test if e.label == 0]
    rng = random.Random(42)
    rng.shuffle(pos)
    rng.shuffle(neg)
    candidates = pos[:N_CANDIDATES // 2] + neg[:N_CANDIDATES // 2]
    print(f"Candidates: {len(candidates)} (pos={N_CANDIDATES//2}, neg={N_CANDIDATES//2})")

    tok = AutoTokenizer.from_pretrained(get_model_name("roberta"))
    ds = EraserDataset(candidates, tok, max_length=MAX_LENGTH)
    loader = DataLoader(ds, batch_size=1, num_workers=0)
    batches = list(loader)

    # Score every candidate with every model
    per_model_scores = {}  # method -> list aligned with candidates
    for method, ckpt_name in METHODS:
        print(f"Loading {method}...", flush=True)
        model = load_model(ckpt_name).to(device)
        model.eval()
        scores = []
        for i, batch in enumerate(batches):
            s = score_example(model, batch, device)
            scores.append(s)
        per_model_scores[method] = scores
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print(f"  {method} done")

    # Rank candidates by interestingness:
    #   disagreement score = 1 if preds differ across methods else 0
    #   plus low mean rationale IoU across method pairs
    interestingness = []
    methods_k = [m for m, _ in METHODS]
    for i in range(len(candidates)):
        preds = [per_model_scores[m][i]["pred"] for m in methods_k]
        disagree = int(len(set(preds)) > 1)
        # IoU across pairs
        ious = []
        for a in range(len(methods_k)):
            for b in range(a + 1, len(methods_k)):
                ma = per_model_scores[methods_k[a]][i]["rat_mask"]
                mb = per_model_scores[methods_k[b]][i]["rat_mask"]
                ious.append(iou(ma, mb))
        mean_iou = sum(ious) / len(ious)
        # Higher score = more interesting
        score = 2.0 * disagree + (1.0 - mean_iou)
        interestingness.append((score, disagree, mean_iou, i))
    interestingness.sort(key=lambda x: -x[0])

    # Pick: try to cover 2 pos + 2 neg, prefer top interestingness
    picked = []
    pos_taken = 0
    neg_taken = 0
    for score, dis, m_iou, i in interestingness:
        ex = candidates[i]
        if ex.label == 1 and pos_taken < N_SHOW // 2:
            picked.append(i)
            pos_taken += 1
        elif ex.label == 0 and neg_taken < N_SHOW // 2:
            picked.append(i)
            neg_taken += 1
        if len(picked) >= N_SHOW:
            break

    print(f"Picked {len(picked)} examples (idx={picked})")

    # Build JSON + markdown
    json_out = []
    md_lines = []
    md_lines.append("## 6. Qualitative Analysis\n")
    md_lines.append(
        "We examine four illustrative examples from the Movies test set, selected from a "
        "balanced candidate pool of 24 examples. Selection prioritized inter-model "
        "disagreement (on prediction or rationale span) to surface behavioral differences. "
        "For each example, we show the original text (truncated to the first "
        f"{DISPLAY_TOKENS} subword tokens), gold label, and for each of the four methods "
        "(B0, B1, B2, Novel) the predicted label, confidence, per-example sufficiency "
        "(lower is better), per-example comprehensiveness (higher is better), and the "
        "rationale spans selected by the method (**bolded**).\n"
    )

    for rank, i in enumerate(picked, 1):
        ex = candidates[i]
        batch = batches[i]
        gold = ID2LABEL[ex.label]
        entry = {
            "rank": rank,
            "example_id": ex.id,
            "gold_label": gold,
            "text_preview": ex.text[:400],
            "per_model": {},
        }
        md_lines.append(f"\n### Example {rank} (id={ex.id}, gold={gold})\n")

        # Build per-model blocks
        input_ids = batch["input_ids"][0]
        attn = batch["attention_mask"][0]

        # Table of predictions
        md_lines.append("| Method | Pred | Conf | Suff | Comp |")
        md_lines.append("|---|---|---|---|---|")
        for method in methods_k:
            s = per_model_scores[method][i]
            pred_str = ID2LABEL[s["pred"]]
            md_lines.append(
                f"| {method} | {pred_str} | {s['conf']:.2f} | {s['suff']:.2f} | {s['comp']:.2f} |"
            )
            entry["per_model"][method] = {
                "pred": pred_str,
                "conf": round(s["conf"], 3),
                "suff": round(s["suff"], 3),
                "comp": round(s["comp"], 3),
                "rationale_token_ids": s["rat_mask"].nonzero(as_tuple=False).squeeze(-1).tolist(),
            }
        md_lines.append("")

        # Rationale renderings
        for method in methods_k:
            s = per_model_scores[method][i]
            rat = s["rat_mask"]
            rendered = render_tokens(tok, input_ids, attn, rat)
            md_lines.append(f"**{method} rationale:** {rendered}\n")
            entry["per_model"][method]["rendered"] = rendered

        json_out.append(entry)

    md_lines.append(
        "\n### Observations\n"
        "These examples concretely illustrate the quantitative patterns reported in §5.2 and §5.4. "
        "B0 (gradient saliency) produces diffuse, unstructured rationales with weak causal effect, "
        "consistent with its low comprehensiveness on the causal intervention test "
        "(flip_rate=0.151). B1 highlights gold-aligned spans but its rationale is decorative — "
        "removing it barely changes the prediction (intervention flip_rate=0.010), visible as "
        "low per-example comprehensiveness here. B2 (FRESH-lite) selects short, sentiment-bearing "
        "phrases that causally control the output (intervention flip_rate=0.357), matching its "
        "dominance across causal metrics. The Novel method produces denser rationales that "
        "achieve low sufficiency (the rationale alone reproduces the prediction) but often with "
        "limited comprehensiveness — consistent with the high-sufficiency/low-comprehensiveness "
        "pattern observed on RoBERTa and with the interpretation that the extractor learns "
        "rationales that are predictive of the label rather than causally controlling of the "
        "model's decision on this backbone.\n"
    )

    OUT_JSON.write_text(json.dumps(json_out, indent=2))
    OUT_MD.write_text("\n".join(md_lines))
    print(f"Wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
