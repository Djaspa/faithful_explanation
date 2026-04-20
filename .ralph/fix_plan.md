# Ralph Fix Plan — Faithful In-Context Explanations

Thesis state: experiments done (Phases 0–7 + causal + qualitative + bootstrap CI).
Report v0.6 exists in markdown (`notes/experiment-report.md`).
LaTeX scaffold `thesis_wip.tex` has chapter stubs only — needs content.
Ranked most-impactful → least. One task per loop.

## P0 — Thesis LaTeX Port (Phase 8)

Source of truth: `notes/experiment-report.md` (v0.6). Do NOT rewrite content; port faithfully, then improve LaTeX formatting only.

- [x] **Port Abstract** — `notes/experiment-report.md` Abstract → `thesis_wip.tex` `\begin{abstract}`. Keep TL;DR numbers exact.
- [x] **Port Chapter 1 Introduction** — frame gap (accuracy ≫ sufficiency), thesis statement, contributions list.
- [x] **Port Chapter 2 Related Work** — group citations (faithfulness metrics, rationale extractors, ERASER, contrastive methods). Add every cite to `references.bib` with stable keys. Verify each key resolves on build.
- [x] **Port Chapter 3 Method** — formal objective `L = L_pred + λ_s·L_suff + λ_c·L_comp + λ_r·L_sparsity + λ_k·L_contiguity`. Use `amsmath` + `align`. Include Gumbel-Softmax extractor equations + three-view forward pass pseudocode (`algorithm`/`algpseudocode`).
- [x] **Port Chapter 4 Experimental Setup** — datasets (Movies/BoolQ/e-SNLI-50% table), backbones (RoBERTa-base, Qwen2.5-0.5B+LoRA r=16/α=32), training hyperparams, evaluation protocol, success gate definition.
- [x] **Port Chapter 5 Results** — subsections §5.1 main, §5.2.1 Movies, §5.2.2 BoolQ, §5.2.4 Statistical Uncertainty (bootstrap CI), §5.4 Causal Tests. Use `booktabs` + `siunitx` `S` columns for metric cells. Convert markdown tables via generator script (see next P0).
- [x] **Port Chapter 6 Qualitative Examples** — 4 examples from `outputs/qualitative_examples.json`. Render bolded-span rationales as `\textbf{...}` inside `quote` or `lstlisting`. Figure/table caption per example.
- [ ] **Port Chapter 7 Discussion** — §8.1 backbone dependence, §8.2 causal findings, §8.3 limitations, §8.4 future work.
- [ ] **Chapter 8 Conclusion** — 1-page summary: contributions, key finding (novel method is backbone-dependent), when to prefer novel vs B2.
- [ ] **Write `scripts/export_latex_tables.py`** — read `outputs/eval_results.json`, `outputs/bootstrap_ci.json`, `outputs/causal_results.json`. Emit `outputs/tables/*.tex` (`\input{}`-able) using `booktabs` + `siunitx`. One file per table. Bold winners, CI in second row or parenthesized.
- [ ] **Write `scripts/export_figures.py`** — generate from JSON: (1) sufficiency-accuracy Pareto scatter, (2) AOPC curves per method, (3) causal intervention bar chart. Save PDF + PNG to `outputs/figures/`. Use matplotlib, one figure per call, tight_layout, color-blind-safe palette.
- [ ] **Wire tables/figures into chapters** — replace inline LaTeX with `\input{outputs/tables/xxx.tex}` and `\includegraphics{outputs/figures/xxx.pdf}`. Add labels `tab:main_movies`, `fig:pareto`, etc. Use `\cref{}` for refs.

## P1 — LaTeX Build Hygiene

- [ ] **Verify build succeeds end-to-end** — `latexmk -pdf thesis_wip.tex` must exit 0 with no undefined refs / missing cites. Log any missing `.sty` packages; list in README for user to `sudo tlmgr install`. Do NOT run sudo from agent.
- [ ] **Fix all undefined references** — every `\ref{}`/`\cite{}` resolves. Grep build log for `LaTeX Warning: Reference` and `Citation`.
- [ ] **biblatex key audit** — every citation key in `thesis_wip.tex` matches a `references.bib` entry. Prune unused entries (`biber --tool --output-file=refs_used.bib`).
- [ ] **Figure/table numbering + captions** — every float has caption + label. `\cref` used consistently; no bare `\ref`.

## P2 — Reproducibility Package (Phase 9)

- [ ] **Write `README.md`** (currently empty) — project blurb, requirements (Python 3.10+, uv, MPS/CUDA, BasicTeX for thesis build), quickstart (`uv sync`, `uv run pytest`), phase-by-phase reproduction commands referencing `scripts/`. Link `notes/experiment-plan.md` + `notes/experiment-report.md`.
- [ ] **Write `scripts/reproduce.sh`** — end-to-end smoke reproduction on MovieReviews subset (single seed, 1 method each). Must run on fresh clone after `uv sync`. Set `OMP_NUM_THREADS=4`; use `set -euo pipefail`.
- [ ] **Pin env** — verify `uv.lock` committed. Document GPU/driver versions in README (RTX 3090 CUDA X.Y, macOS MPS).
- [ ] **Git tag** — after thesis LaTeX builds clean: `git tag -a v0.1-thesis-pilot -m "..."`. Confirm with user before pushing tag.
- [ ] **Optional HF Hub push** — skip unless user asks.

## P3 — Code Quality (lower priority, don't block thesis)

- [ ] **Add tests for novel method** — `tests/test_novel_method.py` covers three-view forward pass shape, Gumbel-Softmax gradient flow, loss component non-negativity. Mirror `tests/test_lora_encoder.py` style.
- [ ] **Add tests for evaluation metrics** — `tests/test_metrics.py` covers sufficiency, comprehensiveness, AOPC, NAOPC on synthetic inputs with known-answer.
- [ ] **Lint + type check pass** — `uv run ruff check .` and `uv run mypy src/` exit 0. Fix or add `# type: ignore[<code>]` with comment only where third-party types absent.
- [ ] **Fill empty `main.py`** — either delete (if unused) or make it route to `scripts/` CLIs.

## Completed

- [x] Phases 0–7 (see `notes/progress_tracker.md`)
- [x] Bootstrap CIs for 24 models
- [x] Qualitative analysis §6
- [x] Causal tests
- [x] LaTeX scaffold + `.latexmkrc` + `references.bib` seed (19 entries)
- [x] Project enabled for Ralph

## Notes / Rules

- **Source of truth for report content**: `notes/experiment-report.md` v0.6. Do not invent numbers — cite from `outputs/*.json`.
- **Do not re-run experiments**: results are frozen. If a bug is found in a result, flag it in `notes/progress_tracker.md`, do not silently re-compute.
- **Log every loop** in `notes/progress_tracker.md` under today's date per CLAUDE.md rules.
- **LaTeX errors**: if build fails due to missing `.sty`, add the package name to README "known missing packages" section and move on — user must run `sudo tlmgr install <pkg>` manually.
- **Never** touch `data/`, `outputs/checkpoints/` (22GB), `mlflow.db`.
- **Commit cadence**: one commit per completed P0/P1/P2 task. Message `thesis: <verb> <what>`.
