"""Export evaluation results to LaTeX tables for thesis inclusion.

Reads outputs/eval_results.json, outputs/bootstrap_ci.json, outputs/causal_results.json.
Emits outputs/tables/*.tex files using booktabs + siunitx, one per table.
Bold winners per column. CI in parentheses where applicable.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
TABLES = OUTPUTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def load_json(name: str) -> list:
    with open(OUTPUTS / name) as f:
        return json.load(f)


def bold(val: str) -> str:
    return rf"\textbf{{{val}}}"


def fmt(v: float, decimals: int = 3) -> str:
    return f"{v:.{decimals}f}"


def best_in_col(rows: list[dict], key: str, higher_better: bool = True) -> str | None:
    vals = [(r["method"], r[key]) for r in rows if r[key] is not None]
    if not vals:
        return None
    best_method = max(vals, key=lambda x: x[1] if higher_better else -x[1])[0]
    return best_method


# ─── Load data ───────────────────────────────────────────────────────────────

eval_results = load_json("eval_results.json")
bootstrap_ci = load_json("bootstrap_ci.json")
causal_results = load_json("causal_results.json")


def parse_run_name(run_name: str) -> dict:
    parts = run_name.replace("_best", "").split("_")
    method = parts[0]
    backbone = parts[1]
    dataset = parts[2]
    seed = int(parts[3].replace("s", ""))
    return {"method": method, "backbone": backbone, "dataset": dataset, "seed": seed}


METHOD_LABELS = {"b0": "B0", "b1": "B1", "b2": "B2", "novel": "Novel"}


# ─── Table: Main results (one per dataset+backbone) ─────────────────────────

def make_main_table(dataset: str, backbone: str, filename: str, caption: str, label: str):
    """Generate main results table averaging over seeds."""
    rows = []
    for method in ["b0", "b1", "b2", "novel"]:
        entries = [
            r for r in eval_results
            if parse_run_name(r["run_name"])["method"] == method
            and parse_run_name(r["run_name"])["backbone"] == backbone
            and parse_run_name(r["run_name"])["dataset"] == dataset
        ]
        if not entries:
            continue
        def avg(key: str) -> float:
            return sum(e[key] for e in entries) / len(entries)
        rows.append({
            "method": method,
            "accuracy": avg("accuracy"),
            "sufficiency": avg("sufficiency"),
            "comprehensiveness": avg("comprehensiveness"),
            "aopc_suff": avg("aopc_sufficiency"),
            "aopc_comp": avg("aopc_comprehensiveness"),
            "token_f1": avg("token_f1"),
        })

    # Determine best per column
    best_acc = best_in_col(rows, "accuracy", higher_better=True)
    best_suff = best_in_col(rows, "sufficiency", higher_better=False)
    best_comp = best_in_col(rows, "comprehensiveness", higher_better=True)
    best_aopc_s = best_in_col(rows, "aopc_suff", higher_better=False)
    best_aopc_c = best_in_col(rows, "aopc_comp", higher_better=True)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lSSSSS}",
        r"\toprule",
        r"{Method} & {Acc} & {Suff $\downarrow$} & {Comp $\uparrow$} & {AOPC-S $\downarrow$} & {AOPC-C $\uparrow$} \\",
        r"\midrule",
    ]

    for r in rows:
        cells = [METHOD_LABELS[r["method"]]]
        for key, best, lower in [
            ("accuracy", best_acc, False),
            ("sufficiency", best_suff, True),
            ("comprehensiveness", best_comp, False),
            ("aopc_suff", best_aopc_s, True),
            ("aopc_comp", best_aopc_c, False),
        ]:
            val = fmt(r[key])
            if r["method"] == best:
                val = bold(val)
            cells.append(val)
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    (TABLES / filename).write_text("\n".join(lines) + "\n")


make_main_table(
    "movies", "roberta", "main_movies_roberta.tex",
    "Main results on MovieReviews (RoBERTa-base). Averaged over seeds 42 and 1337.",
    "tab:main-movies-roberta",
)
make_main_table(
    "movies", "qwen", "main_movies_qwen.tex",
    "Main results on MovieReviews (Qwen2.5-0.5B + LoRA). Averaged over seeds 42 and 1337.",
    "tab:main-movies-qwen",
)
make_main_table(
    "boolq", "roberta", "main_boolq_roberta.tex",
    "Main results on BoolQ (RoBERTa-base). Seed 42.",
    "tab:main-boolq-roberta",
)
make_main_table(
    "boolq", "qwen", "main_boolq_qwen.tex",
    "Main results on BoolQ (Qwen2.5-0.5B + LoRA). Seed 42.",
    "tab:main-boolq-qwen",
)


# ─── Table: Bootstrap CIs (one per dataset, seed 42 only) ───────────────────

def make_ci_table(dataset: str, filename: str, caption: str, label: str):
    rows = []
    for method in ["b0", "b1", "b2", "novel"]:
        for backbone in ["roberta", "qwen"]:
            target = f"{method}_{backbone}_{dataset}_s42_best"
            entry = next((e for e in bootstrap_ci if e["run_name"] == target), None)
            if not entry:
                continue
            rows.append({
                "method": method,
                "backbone": backbone,
                "acc_mean": entry["accuracy"]["mean"],
                "acc_ci": (entry["accuracy"]["ci_lo"], entry["accuracy"]["ci_hi"]),
                "suff_mean": entry["sufficiency"]["mean"],
                "suff_ci": (entry["sufficiency"]["ci_lo"], entry["sufficiency"]["ci_hi"]),
                "comp_mean": entry["comprehensiveness"]["mean"],
                "comp_ci": (entry["comprehensiveness"]["ci_lo"], entry["comprehensiveness"]["ci_hi"]),
            })

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"{Method} & {Backbone} & {Accuracy} & {Sufficiency} & {Comprehensiveness} \\",
        r"\midrule",
    ]

    def ci_str(mean: float, ci: tuple) -> str:
        return f"{fmt(mean)} [{fmt(ci[0])}, {fmt(ci[1])}]"

    for r in rows:
        line = (
            f"{METHOD_LABELS[r['method']]} & "
            f"{r['backbone'].capitalize()} & "
            f"{ci_str(r['acc_mean'], r['acc_ci'])} & "
            f"{ci_str(r['suff_mean'], r['suff_ci'])} & "
            f"{ci_str(r['comp_mean'], r['comp_ci'])} \\\\"
        )
        lines.append(line)

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    (TABLES / filename).write_text("\n".join(lines) + "\n")


make_ci_table(
    "movies", "ci_movies.tex",
    "Bootstrap 95\\% CIs on MovieReviews (seed 42, $n=199$, 1000 replicates).",
    "tab:ci-movies",
)
make_ci_table(
    "boolq", "ci_boolq.tex",
    "Bootstrap 95\\% CIs on BoolQ (seed 42, $n=500$, 1000 replicates).",
    "tab:ci-boolq",
)


# ─── Table: Causal intervention tests ────────────────────────────────────────

def make_causal_table():
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Causal intervention tests on MovieReviews (RoBERTa, seed 42).}",
        r"\label{tab:causal}",
        r"\begin{tabular}{lSSSS}",
        r"\toprule",
        r"{Method} & {Early Ans.\ Stability} & {Reduction Flip} & {Intervention Flip} & {Prob Drop} \\",
        r"\midrule",
    ]

    method_order = ["b0", "b1", "b2", "novel"]
    rows = []
    for m in method_order:
        target = f"{m}_roberta_movies_s42_best"
        entry = next((e for e in causal_results if e["run_name"] == target), None)
        if not entry:
            continue
        rows.append({
            "method": m,
            "stability": entry["early_answering_stability"],
            "red_flip": entry["input_reduction_flip_rate"],
            "int_flip": entry["intervention_flip_rate"],
            "prob_drop": entry["intervention_avg_prob_drop"],
        })

    # Best: stability=lower better (less reliance on position), red_flip=higher,
    # int_flip=higher, prob_drop=higher
    best_stab = best_in_col(rows, "stability", higher_better=False)
    best_red = best_in_col(rows, "red_flip", higher_better=True)
    best_int = best_in_col(rows, "int_flip", higher_better=True)
    best_prob = best_in_col(rows, "prob_drop", higher_better=True)

    for r in rows:
        cells = [METHOD_LABELS[r["method"]]]
        for key, best in [
            ("stability", best_stab),
            ("red_flip", best_red),
            ("int_flip", best_int),
            ("prob_drop", best_prob),
        ]:
            val = fmt(r[key])
            if r["method"] == best:
                val = bold(val)
            cells.append(val)
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    (TABLES / "causal.tex").write_text("\n".join(lines) + "\n")


make_causal_table()

print(f"Generated {len(list(TABLES.glob('*.tex')))} tables in {TABLES}/")
for f in sorted(TABLES.glob("*.tex")):
    print(f"  {f.name}")
