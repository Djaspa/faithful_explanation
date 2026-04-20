"""Export evaluation figures for thesis inclusion.

Generates from outputs/*.json:
  1. Sufficiency-accuracy Pareto scatter (Movies, both backbones)
  2. AOPC bar chart per method (Movies, both backbones)
  3. Causal intervention bar chart (Movies/RoBERTa)

Saves PDF + PNG to outputs/figures/. Color-blind-safe palette (IBM).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# IBM color-blind-safe palette
COLORS = {
    "b0": "#648FFF",
    "b1": "#785EF0",
    "b2": "#DC267F",
    "novel": "#FE6100",
}
MARKERS = {"b0": "o", "b1": "s", "b2": "^", "novel": "D"}
METHOD_LABELS = {"b0": "B0 (Saliency)", "b1": "B1 (Supervised)", "b2": "B2 (FRESH)", "novel": "Novel"}


def load_json(name: str) -> list:
    with open(OUTPUTS / name) as f:
        return json.load(f)


def parse_run_name(run_name: str) -> dict:
    parts = run_name.replace("_best", "").split("_")
    return {
        "method": parts[0],
        "backbone": parts[1],
        "dataset": parts[2],
        "seed": int(parts[3].replace("s", "")),
    }


def save(fig, name: str):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  {name}.pdf / .png")


eval_results = load_json("eval_results.json")
causal_results = load_json("causal_results.json")


# ─── Figure 1: Sufficiency-Accuracy Pareto scatter (Movies) ─────────────────

def fig_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for ax, backbone, title in [
        (axes[0], "roberta", "RoBERTa-base"),
        (axes[1], "qwen", "Qwen2.5-0.5B + LoRA"),
    ]:
        for method in ["b0", "b1", "b2", "novel"]:
            entries = [
                r for r in eval_results
                if parse_run_name(r["run_name"])["method"] == method
                and parse_run_name(r["run_name"])["backbone"] == backbone
                and parse_run_name(r["run_name"])["dataset"] == "movies"
            ]
            accs = [e["accuracy"] for e in entries]
            suffs = [e["sufficiency"] for e in entries]
            ax.scatter(
                accs, suffs,
                c=COLORS[method], marker=MARKERS[method],
                s=80, label=METHOD_LABELS[method], zorder=3,
            )

        ax.set_xlabel("Accuracy")
        ax.set_ylabel("Sufficiency ↓")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_xlim(0.5, 1.0)

    axes[1].legend(loc="upper left", framealpha=0.9)
    fig.suptitle("Accuracy vs Sufficiency (MovieReviews)", fontsize=13)
    fig.tight_layout()
    save(fig, "pareto_suff_acc")


# ─── Figure 2: AOPC bar chart (Movies, seed-averaged) ───────────────────────

def fig_aopc_bars():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, backbone, title in [
        (axes[0], "roberta", "RoBERTa-base"),
        (axes[1], "qwen", "Qwen2.5-0.5B + LoRA"),
    ]:
        methods = ["b0", "b1", "b2", "novel"]
        aopc_s = []
        aopc_c = []
        for method in methods:
            entries = [
                r for r in eval_results
                if parse_run_name(r["run_name"])["method"] == method
                and parse_run_name(r["run_name"])["backbone"] == backbone
                and parse_run_name(r["run_name"])["dataset"] == "movies"
            ]
            aopc_s.append(np.mean([e["aopc_sufficiency"] for e in entries]))
            aopc_c.append(np.mean([e["aopc_comprehensiveness"] for e in entries]))

        x = np.arange(len(methods))
        width = 0.35
        ax.bar(x - width / 2, aopc_s, width, label="AOPC-Suff ↓", color="#648FFF")
        ax.bar(x + width / 2, aopc_c, width, label="AOPC-Comp ↑", color="#FE6100")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m].split(" ")[0] for m in methods])
        ax.set_ylabel("AOPC")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("AOPC Metrics (MovieReviews, seed-averaged)", fontsize=13)
    fig.tight_layout()
    save(fig, "aopc_bars")


# ─── Figure 3: Causal intervention bar chart ─────────────────────────────────

def fig_causal_bars():
    fig, ax = plt.subplots(figsize=(7, 4.5))

    methods = ["b0", "b1", "b2", "novel"]
    metrics = [
        ("intervention_flip_rate", "Intervention Flip"),
        ("intervention_avg_prob_drop", "Prob Drop"),
        ("input_reduction_flip_rate", "Reduction Flip"),
    ]

    x = np.arange(len(methods))
    width = 0.25
    colors = ["#648FFF", "#FE6100", "#785EF0"]

    for i, (key, label) in enumerate(metrics):
        vals = []
        for method in methods:
            target = f"{method}_roberta_movies_s42_best"
            entry = next((e for e in causal_results if e["run_name"] == target), None)
            vals.append(entry[key] if entry else 0)
        ax.bar(x + i * width - width, vals, width, label=label, color=colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].split(" ")[0] for m in methods])
    ax.set_ylabel("Rate")
    ax.set_title("Causal Intervention Tests (Movies/RoBERTa, seed 42)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "causal_bars")


print(f"Generating figures to {FIGURES}/")
fig_pareto()
fig_aopc_bars()
fig_causal_bars()
print("Done.")
