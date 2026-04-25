# Experiment Plan: Faithful In-Context Explanations

**Created:** 2026-04-09
**Last Updated:** 2026-04-09
**Current Phase:** Phase 5 next
**Plan version:** v1.0

---

## TL;DR

Novel training objective that closes the accuracy-faithfulness gap on the ERASER
benchmark, validated across 3 task types (sentiment, QA, NLI) with two backbones
(RoBERTa-base and Qwen2.5-0.5B + LoRA), using a three-view loss (full, rationale,
complement) with sufficiency and comprehensiveness regularizers. Most training
happens locally on Mac Studio M4 Max; RunPod RTX 3090 ($10 / ~45 GPU-hours) is
used surgically for the one dataset (e-SNLI 50% subset) that doesn't fit the
local 10-hour-per-run ceiling.

**Success gate:** +10–15 pts sufficiency/comprehensiveness vs strongest baseline,
accuracy within ±2 pts of vanilla, passes ≥2 of 3 causal intervention tests,
generalizes across ≥3 ERASER datasets.

---

## Checkpoint Status

Update these boxes as phases complete. This is the primary restart mechanism — if
the session crashes, the next session reads this file first and resumes from the
last unchecked box.

- [x] **Phase 0** — Environment & Infrastructure (local) _(completed 2026-04-10)_
- [x] **Phase 1** — Literature Update (local, parallel with Phase 0) _(completed 2026-04-10)_
- [x] **Phase 2** — Data Acquisition & Preprocessing (local) _(completed 2026-04-10)_
- [x] **Phase 3** — Baselines Implementation (local) _(completed 2026-04-10)_
- [x] **Phase 4** — Novel Method Implementation (local) _(completed 2026-04-10)_
- [ ] **Phase 5** — Pilot Hyperparameter Sweep (local, MovieReviews only)
- [ ] **Phase 6a** — Main Runs: MovieReviews (local)
- [ ] **Phase 6b** — Main Runs: BoolQ (local)
- [ ] **Phase 6c** — Main Runs: e-SNLI 50% subset (RunPod)
- [ ] **Phase 6d** — Ablation Study (local)
- [ ] **Phase 6e** — Multi-seed headline runs (RunPod)
- [ ] **Phase 7** — Evaluation & Causal Tests (local)
- [ ] **Phase 8** — Analysis & Report (local)
- [ ] **Phase 9** — Reproducibility Package (local)

---

## Confirmed Decisions

All decisions below were made on 2026-04-09 and are frozen unless the plan is
explicitly revised.

### Compute
- **Local:** Mac Studio M4 Max 36 GB, MPS backend, `MPS_FALLBACK=1`
- **Remote:** RunPod RTX 3090 24 GB Community Cloud @ $0.22/hr, $10 budget
- **Per-run local ceiling:** 10 hours. Any run that exceeds this moves to RunPod.

### Datasets (3 task types, ERASER suite)
| Dataset | Task | Where trained | Scope |
|---|---|---|---|
| MovieReviews | Sentiment | Local | Full |
| BoolQ | QA | Local | Full |
| e-SNLI | NLI | RunPod | **50% subset** |

### Backbones
- **RoBERTa-base** (125 M params) — primary encoder
- **Qwen2.5-0.5B** with LoRA — modern decoder-only LM angle, prompt-based extractor (Option A)

### Baselines (for comparison against novel method)
- **B0** — Vanilla classifier (no rationale training, post-hoc saliency)
- **B1** — Supervised rationale, joint training with token-level BCE on gold rationales
- **B2** — FRESH-lite: support → extractor → predictor pipeline, shared backbone
- ~~**B3** — Lei et al. 2016 (dropped; justification in §Scope Decisions below)~~

### Novel Method Loss
```
L = L_pred(full)
  + λ_s · L_suff(rationale-only)
  + λ_c · L_comp(complement-only)
  + λ_r · L_sparsity(z, target_ratio)
  + λ_k · L_contiguity(z)
```
- Rationale extractor: token-level binary head w/ Gumbel-Softmax straight-through
- Three-view training: full input, `x ⊙ z`, `x ⊙ (1−z)`
- Unsupervised w.r.t. gold rationales (differentiates from B1)

### Pilot Sweep: 5 runs (not 20)
Targeted manual search on MovieReviews/RoBERTa-base:

| Run | λ_s | λ_c | target_ratio | lr | Intent |
|---|---|---|---|---|---|
| 1 | 0.5 | 0.5 | 0.25 | 2e-5 | FRESH-era baseline |
| 2 | 1.0 | 0.5 | 0.25 | 2e-5 | sufficiency-heavy |
| 3 | 0.5 | 1.0 | 0.25 | 2e-5 | comprehensiveness-heavy |
| 4 | 1.0 | 1.0 | 0.15 | 2e-5 | balanced + short rationales |
| 5 | 1.0 | 1.0 | 0.40 | 2e-5 | balanced + long rationales |

Selection rule: best val sufficiency **subject to** val accuracy ≥ B0 − 2 pts.
Fallback if no run passes the gate: fix λ_s = λ_c = 0.5, flag as negative finding.

### Seeds
- Main runs: 1 seed per cell
- Headline cells (novel method on all 3 datasets): 2 seeds (funded by RunPod stretch)
- All statistical claims use bootstrap CI (1000 resamples) over eval set

### Scope Decisions

**Dropped from scope:**

1. **B3 Lei et al. 2016 Generator-Encoder**
   - **Why:** REINFORCE training is high-variance and requires careful tuning that would
     consume disproportionate budget. The supervised-rationale baseline (B1) and FRESH-lite
     (B2) together span the design space (supervised vs discovered rationales), so dropping
     B3 does not leave a gap in the comparison axis.
   - **Report section:** explicitly documented in §"Scope Decisions" of `experiment-report.md`.

2. **FEVER, e-SNLI full**
   - **Why:** Per-run cost > 5 GPU-hours on the only dataset that must use GPU (e-SNLI).
     FEVER's rationale annotations are also the flakiest in ERASER. The 50% e-SNLI subset
     preserves the NLI task-type generalization claim at 1/2 the cost.
   - **Report section:** future work.

3. **DeBERTa-v3 backbone**
   - **Why:** Adds backbone surface area without answering a new research question. The
     RoBERTa + Qwen pairing already covers encoder and decoder-only architectures.
   - **Report section:** future work.

4. **3 seeds on all cells**
   - **Why:** Would triple the compute budget. Bootstrap CIs on eval set + 2 seeds on
     headline cells provide statistical rigor at 1/3 the cost.

---

## Budget Allocation

### Mac Studio M4 Max (local, "free")
All of Phases 0, 1, 2, 3, 4, 5, 7, 8, 9, plus:
- Phase 6a: MovieReviews — 16 runs (4 methods × 2 backbones × 2 seeds), ~6–8 h total
- Phase 6b: BoolQ — 8 runs (4 methods × 2 backbones × 1 seed), ~16–24 h spread
- Phase 6d: Ablation — 4 runs on MovieReviews/RoBERTa, ~1 h

### RunPod RTX 3090 ($10 / ~45 hr)
| Block | Hours | Purpose |
|---|---|---|
| Pod setup / data sync | 2 | one-time overhead |
| Phase 6c: e-SNLI 50% RoBERTa | 12 | 4 methods × 1 backbone × 1 seed |
| Phase 6c: e-SNLI 50% Qwen+LoRA | 6 | 4 methods × 1 backbone × 1 seed |
| Phase 6e: multi-seed headline | 8 | novel method × 3 datasets × 2nd seed |
| Causal interventions on e-SNLI | 2 | eval-only, if not feasible local |
| **Slack** | **15** | debugging, reruns, stretch |
| **Total** | **45** | exactly at budget |

**Cost controls:**
- Preprocess all data locally, upload tokenized tensors via network volume
- Stop pod between sessions — persistent volume keeps state
- Wall-clock cap in every training script with auto-stop
- Per-second billing means partial hours are cheap

---

## Phase 0 — Environment & Infrastructure

**Status:** 🟡 In Progress
**Location:** Local (Mac Studio)
**Estimated time:** 1–2 hours

### Prerequisites
- `uv` installed
- Git repo at `/Users/djaspa/Documents/msai/Thesis` on `main` branch
- `CLAUDE.md`, `notes/`, `papers/` already present

### Tasks
1. Add runtime dependencies: `torch`, `transformers`, `datasets`, `accelerate`, `peft`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`, `hydra-core`, `omegaconf`
2. Add dev dependencies: `pytest`, `ruff`, `black`, `mypy`, `ipykernel`, `jupyter`
3. Create directory structure:
   ```
   src/data/         # dataset loaders, preprocessors
   src/models/       # encoder, rationale head, predictor, Qwen adapter
   src/losses/       # faithfulness losses
   src/training/     # training loop, scheduler, eval callbacks
   src/evaluation/   # sufficiency, comprehensiveness, AOPC, causal probes
   src/utils/        # seed, logging, I/O helpers
   configs/data/     # one YAML per dataset
   configs/model/    # one YAML per model
   configs/train/    # training hyperparameters
   configs/eval/     # evaluation configs
   scripts/          # CLI entry points (train, eval, download)
   tests/            # pytest suite
   ```
4. Write `src/utils/seed.py` — deterministic seeding for torch, numpy, random, transformers
5. Write `src/utils/device.py` — device detection helper (MPS / CUDA / CPU)
6. Smoke test: `python -c "import torch; print(torch.backends.mps.is_available())"` → must print `True`
7. Confirm MLflow still works: `uv run python -c "from src.tracking import init_tracking; print(init_tracking())"`

### Artifacts
- Updated `pyproject.toml` and `uv.lock`
- Directory scaffold
- `src/utils/seed.py`
- `src/utils/device.py`

### Completion criteria
- [ ] `uv sync` succeeds
- [ ] MPS backend verified available
- [ ] Directory scaffold created
- [ ] Seed utility importable and returns deterministic outputs
- [ ] MLflow tracking still works

### Restart command
```bash
cd /Users/djaspa/Documents/msai/Thesis
uv sync
uv run python -c "import torch; assert torch.backends.mps.is_available()"
```

---

## Phase 1 — Literature Update

**Status:** ⚪ Not started
**Location:** Local (sub-agent + Parallel MCP)
**Runs in parallel with:** Phase 0
**Estimated time:** 30–60 min (mostly wall-clock for deep research)

### Prerequisites
- Parallel MCP installed and working (confirmed in `progress_tracker.md` 2026-04-08)
- `papers/` directory exists

### Tasks
1. Launch a `general-purpose` sub-agent that:
   - Runs Parallel MCP `web_search_preview` queries targeting:
     - Faithfulness regularization training objectives published Jan 2025 – Apr 2026
     - Rationale-extractor architectures for small decoder-only LLMs
     - Any ERASER benchmark results post-2024
     - Sufficiency/comprehensiveness metric variants or critiques
   - Uses `web_fetch` on the top 5–10 most relevant URLs
   - Downloads new PDFs (if any) to `papers/` with numbered prefixes continuing from 21
   - **Appends** a `## 2026 Update` section to `notes/research-overview.md` (does not overwrite)
   - Summarizes findings in < 500 words, flagging any methods that should change our loss design

### Artifacts
- Updated `notes/research-overview.md` (append-only)
- New PDFs in `papers/` (0–5 expected)
- Summary paragraph in the sub-agent's return message

### Completion criteria
- [ ] Sub-agent returns
- [ ] `notes/research-overview.md` has `## 2026 Update` section
- [ ] Any loss-design implications noted in this plan under "Deviations from plan"

### Restart command
```
Launch general-purpose sub-agent with the literature-update prompt
(see §Sub-agent Prompts below)
```

---

## Phase 2 — Data Acquisition & Preprocessing

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 2–3 hours

### Prerequisites
- Phase 0 complete (dependencies installed)

### Tasks
1. Download ERASER data:
   - MovieReviews via HuggingFace `datasets` (`movie_rationales`) if available, else ERASER zip
   - BoolQ via ERASER zip from `http://www.eraserbenchmark.com/zipped/boolq.tar.gz` (SHA256 verify)
   - e-SNLI via HuggingFace `datasets` (`esnli`)
2. Implement unified schema loader in `src/data/schema.py`:
   ```python
   @dataclass
   class Example:
       id: str
       tokens: list[str]
       token_offsets: list[tuple[int, int]]
       label: int
       gold_rationale_mask: list[bool]
       split: str  # "train" | "val" | "test"
   ```
3. Per-dataset loaders in `src/data/{movies,boolq,esnli}.py`
4. 50% subsample e-SNLI train/val/test deterministically (seed=42), save sampled IDs to `data/esnli_sample_ids.json` for reproducibility
5. Tokenizer cache: tokenize each example with RoBERTa-base tokenizer and Qwen2.5-0.5B tokenizer, save as `torch.save` tensors to `data/tokenized/{dataset}_{tokenizer}.pt`
6. Audit notebook `notebooks/01_data_audit.ipynb`:
   - Label balance per split
   - Rationale coverage %
   - Sequence-length histogram
   - Rendered examples with rationale overlay
7. Upload tokenized e-SNLI tensors to RunPod network volume (deferred until Phase 6c)

### Artifacts
- `data/` directory (gitignored) with raw and tokenized data
- `src/data/schema.py`, `src/data/{movies,boolq,esnli}.py`
- `scripts/download_eraser.sh` with SHA256 verification
- `notebooks/01_data_audit.ipynb`

### Completion criteria
- [ ] All 3 datasets loaded into unified schema
- [ ] Tokenized tensors saved and reloadable
- [ ] Audit notebook runs end-to-end with no errors
- [ ] No label imbalance surprises (or documented)

### Restart command
```bash
cd /Users/djaspa/Documents/msai/Thesis
bash scripts/download_eraser.sh
uv run python -m src.data.preprocess --all
uv run jupyter nbconvert --to notebook --execute notebooks/01_data_audit.ipynb
```

---

## Phase 3 — Baselines Implementation

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 4–6 hours

### Prerequisites
- Phase 2 complete

### Tasks
1. `src/models/encoder.py` — RoBERTa-base wrapper with classification head
2. `src/models/qwen_classifier.py` — Qwen2.5-0.5B + LoRA with classification via prompt-based extraction
3. `src/training/loop.py` — generic training loop (Lightning-style, but minimal dependency)
4. **B0 Vanilla classifier:** `src/models/baselines/b0_vanilla.py`
5. **B1 Supervised rationale:** `src/models/baselines/b1_supervised_rationale.py` (joint prediction + token BCE)
6. **B2 FRESH-lite:** `src/models/baselines/b2_fresh_lite.py` (3-step pipeline, shared backbone)
7. Post-hoc rationale extraction for B0: gradient × input, attention rollout
8. `configs/model/{b0,b1,b2}.yaml` — one config per baseline

### Artifacts
- Baseline model modules
- Config YAMLs
- Unit tests in `tests/test_baselines.py`

### Completion criteria
- [ ] All 3 baselines train for 1 epoch on MovieReviews without error
- [ ] All 3 baselines produce a rationale mask at eval time
- [ ] Unit tests pass

### Restart command
```bash
uv run pytest tests/test_baselines.py
uv run python -m src.training.loop --config configs/model/b0.yaml --dataset movies --epochs 1 --smoke-test
```

---

## Phase 4 — Novel Method Implementation

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 6–10 hours

### Prerequisites
- Phase 3 complete

### Tasks
1. `src/models/rationale_extractor.py` — token-level binary head, Gumbel-Softmax straight-through, temperature schedule
2. `src/models/novel_method.py` — three-view predictor wrapping an encoder
3. `src/losses/faithfulness.py`:
   - `sufficiency_loss(logits_rationale, labels)`
   - `comprehensiveness_loss(logits_complement, labels)` — e.g. KL to uniform or negative CE
   - `sparsity_loss(z, target_ratio)` — squared difference from target mean
   - `contiguity_loss(z)` — sum of |z[i] − z[i−1]|
4. `src/losses/total.py` — weighted combination with configurable λs
5. `src/models/qwen_novel.py` — Qwen adapter: prompt-based extraction with three-view loss applied to label-token logits
6. `configs/model/novel.yaml` — default config

### Artifacts
- Novel method modules
- Loss modules with unit tests
- `tests/test_losses.py` — verifies each loss term on synthetic inputs

### Completion criteria
- [ ] Novel method trains for 1 epoch on MovieReviews without NaN
- [ ] Each loss term tested independently
- [ ] Gradients flow through Gumbel-Softmax (verify with `.grad` on extractor params)
- [ ] Qwen adapter produces valid rationale spans

### Restart command
```bash
uv run pytest tests/test_losses.py
uv run python -m src.training.loop --config configs/model/novel.yaml --dataset movies --epochs 1 --smoke-test
```

---

## Phase 5 — Pilot Hyperparameter Sweep

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 3–5 hours

### Prerequisites
- Phase 4 complete

### Tasks
1. Run the 5 configs from §Pilot Sweep table above on MovieReviews/RoBERTa-base
2. Log all metrics to MLflow
3. Select best config by rule: **max val sufficiency** s.t. **val acc ≥ B0 val acc − 2**
4. Save chosen config to `configs/model/novel_best.yaml`
5. Document selection in `notes/pilot-sweep-results.md`

### Artifacts
- MLflow runs tagged `pilot_sweep`
- `configs/model/novel_best.yaml`
- `notes/pilot-sweep-results.md`

### Completion criteria
- [ ] All 5 runs completed
- [ ] Best config selected and saved
- [ ] Selection rationale documented

### Restart command
```bash
uv run python scripts/run_pilot_sweep.py
```

---

## Phase 6 — Main Training Runs

Split into 5 sub-phases for checkpoint granularity.

### Phase 6a — MovieReviews (local)

**Estimated time:** 6–8 h
**Runs:** 4 methods × 2 backbones × 2 seeds = 16 runs
**Dataset:** MovieReviews

- [ ] B0 RoBERTa seed 42
- [ ] B0 RoBERTa seed 1337
- [ ] B1 RoBERTa seed 42
- [ ] B1 RoBERTa seed 1337
- [ ] B2 RoBERTa seed 42
- [ ] B2 RoBERTa seed 1337
- [ ] Novel RoBERTa seed 42
- [ ] Novel RoBERTa seed 1337
- [ ] B0 Qwen+LoRA seed 42
- [ ] B0 Qwen+LoRA seed 1337
- [ ] B1 Qwen+LoRA seed 42
- [ ] B1 Qwen+LoRA seed 1337
- [ ] B2 Qwen+LoRA seed 42
- [ ] B2 Qwen+LoRA seed 1337
- [ ] Novel Qwen+LoRA seed 42
- [ ] Novel Qwen+LoRA seed 1337

### Phase 6b — BoolQ (local)

**Estimated time:** 16–24 h (spread across sessions)
**Runs:** 4 methods × 2 backbones × 1 seed = 8 runs

- [ ] B0 RoBERTa
- [ ] B1 RoBERTa
- [ ] B2 RoBERTa
- [ ] Novel RoBERTa
- [ ] B0 Qwen+LoRA
- [ ] B1 Qwen+LoRA
- [ ] B2 Qwen+LoRA
- [ ] Novel Qwen+LoRA

**Fallback rule:** if any single run > 6 h on M4 Max, move that model type to RunPod.

### Phase 6c — e-SNLI 50% (RunPod)

**Estimated time:** ~18 GPU-hr
**Runs:** 4 methods × 2 backbones × 1 seed = 8 runs

- [ ] Provision RunPod RTX 3090 pod + network volume
- [ ] Rsync tokenized e-SNLI data to volume
- [ ] B0 RoBERTa
- [ ] B1 RoBERTa
- [ ] B2 RoBERTa
- [ ] Novel RoBERTa
- [ ] B0 Qwen+LoRA
- [ ] B1 Qwen+LoRA
- [ ] B2 Qwen+LoRA
- [ ] Novel Qwen+LoRA
- [ ] Sync checkpoints + MLflow back to local
- [ ] Stop pod

### Phase 6d — Ablation (local)

**Estimated time:** ~1 h
**Runs:** 4 ablation runs on MovieReviews/RoBERTa, each λ turned off in turn

- [ ] Novel w/o L_suff (λ_s = 0)
- [ ] Novel w/o L_comp (λ_c = 0)
- [ ] Novel w/o L_sparsity (λ_r = 0)
- [ ] Novel w/o L_contiguity (λ_k = 0)

### Phase 6e — Multi-seed headline (RunPod)

**Estimated time:** ~8 GPU-hr
**Runs:** Novel method × 3 datasets × 2nd seed (seed 1337 if 6a/6b/6c used seed 42 only)

- [ ] Novel RoBERTa MovieReviews seed 1337 (if not already in 6a)
- [ ] Novel RoBERTa BoolQ seed 1337
- [ ] Novel RoBERTa e-SNLI seed 1337

### Completion criteria (Phase 6 overall)
- [ ] All 6a–6e checkboxes completed
- [ ] MLflow DB contains ≥36 runs with complete metrics
- [ ] All checkpoints stored in `mlruns/artifacts` or RunPod volume synced back

---

## Phase 7 — Evaluation & Causal Tests

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 3–5 hours

### Prerequisites
- Phase 6 complete

### Tasks
1. Implement `src/evaluation/metrics.py`:
   - `sufficiency(model, example, rationale_mask)` — ERASER definition
   - `comprehensiveness(model, example, rationale_mask)`
   - `aopc_deletion(model, example, rationale_mask, bins=6)`
   - `token_f1(pred_mask, gold_mask)` — plausibility sanity check only
2. Implement `src/evaluation/causal.py`:
   - `early_answering_probe(model, example, prefix_lengths)`
   - `input_reduction(model, example, max_steps)`
   - `rationale_intervention(model, example)` — [MASK] replacement, label flip rate
3. `scripts/evaluate_all.py` — iterate over all MLflow runs, compute full metric suite, save to `outputs/metrics.parquet`
4. Bootstrap CIs via `src/evaluation/bootstrap.py` — 1000 resamples, 95% CI

### Artifacts
- Evaluation code
- `outputs/metrics.parquet` with all runs × all metrics × CIs
- Unit tests for each metric

### Completion criteria
- [ ] All metrics implemented and unit-tested
- [ ] `outputs/metrics.parquet` contains every Phase 6 run
- [ ] Bootstrap CIs computed for every point estimate

### Restart command
```bash
uv run pytest tests/test_metrics.py
uv run python scripts/evaluate_all.py
```

---

## Phase 8 — Analysis & Report

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 4–6 hours

### Tasks
1. `notebooks/02_results.ipynb` produces:
   - Main results table (4 methods × 3 datasets × 6 metrics, with CIs)
   - Ablation table
   - Sufficiency-accuracy Pareto plot
   - AOPC curves per method
   - Causal intervention results table
   - Qualitative examples (HTML export with rationale highlighting)
   - Budget accounting table (actual hours vs planned)
2. Export figures to `outputs/figures/` (PDF + PNG)
3. Export tables to `outputs/tables/` (CSV + LaTeX)
4. Write `notes/experiment-report.md` with sections:
   1. Abstract + TL;DR table
   2. Method (formal objective, encoder + decoder adaptations)
   3. Experimental setup
   4. **Scope Decisions** (§ above copied in)
   5. Main results
   6. Ablation results
   7. Causal intervention results
   8. Qualitative examples
   9. **Budget Report** (planned vs actual, lessons learned)
   10. Discussion, limitations, future work

### Artifacts
- `notebooks/02_results.ipynb`
- `outputs/figures/`, `outputs/tables/`
- `notes/experiment-report.md`

### Completion criteria
- [ ] Success gate evaluated (see §TL;DR): pass / partial / fail explicitly stated in report
- [ ] Report is self-contained and publishable as thesis chapter draft

---

## Phase 9 — Reproducibility Package

**Status:** ⚪ Not started
**Location:** Local (Mac Studio)
**Estimated time:** 2–3 hours

### Tasks
1. `scripts/reproduce.sh` — single script that reproduces headline numbers
2. Update `README.md` with exact `uv` commands to run each phase
3. Pin `uv.lock` and document GPU/driver versions
4. Optionally push checkpoints to HuggingFace Hub
5. Git tag: `v0.1-thesis-pilot`

### Completion criteria
- [ ] `reproduce.sh` runs end-to-end on a fresh clone (smoke test on MovieReviews subset)
- [ ] README has working commands
- [ ] Git tagged

---

## Sub-agent Usage

| Phase | Agent | Task | Parallel with |
|---|---|---|---|
| Phase 0 | `general-purpose` | Scaffold repo tree + stubs (optional; can do inline) | Phase 1 |
| Phase 1 | `general-purpose` | Literature update via Parallel MCP + PDF download + append to research-overview.md | Phase 0 |
| Phase 2 | `Explore` | Extract loss formulations from existing `papers/` PDFs | Phase 2 loaders |
| Phase 2 | `general-purpose` | Implement ERASER loaders + audit notebook | Phase 2 PDF extract |
| Phase 3 | `general-purpose` (worktree) | Implement B2 FRESH-lite in isolation | Main branch work |
| Phase 4 | `Plan` | Review loss design before coding | (blocking) |
| Any refactor | `simplify` skill | Review changed code | — |

### Sub-agent Prompts (canonical versions for restart)

#### Phase 1 literature update prompt
```
You are updating the literature review for a thesis on "Faithful In-Context
Explanations" — a novel training method to close the gap between model accuracy
and explanation faithfulness on the ERASER benchmark.

Context: read notes/research-overview.md first to understand what has already
been surveyed. Also read notes/initial-experiment-assessment.md for the thesis
framing.

Task: use the Parallel MCP web_search_preview tool to find relevant work
published between January 2025 and April 2026 on:
1. Faithfulness regularization training objectives for NLP (any architecture)
2. Rationale extractor architectures for small decoder-only LLMs
3. ERASER benchmark results post-2024 (is anyone still using it?)
4. Sufficiency/comprehensiveness metric variants or critiques

For each query, use at most 3 keyword queries. Then use web_fetch on the 5
most relevant URLs to extract content. Download any directly-relevant PDFs to
papers/ with numbered prefixes continuing from 21 (22_, 23_, etc.).

Finally, APPEND (do not overwrite) a "## 2026 Update" section to
notes/research-overview.md summarizing findings in <500 words, and explicitly
flag any methods or findings that should change our loss design:

  L = L_pred + λ_s·L_suff + λ_c·L_comp + λ_r·L_sparsity + λ_k·L_contiguity

Return a concise summary of what you found and any recommended plan changes.
```

---

## Deviations from Plan

Log any changes made to the plan after 2026-04-09. Format:
- **YYYY-MM-DD — Phase X — [brief title]:** description. Reason.

(None yet.)

---

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| MPS backend ops fall back to CPU unexpectedly | High | Medium | `MPS_FALLBACK=1`, measure early, switch to CPU or RunPod if severe |
| ERASER download links stale | Medium | Medium | HF `datasets` first, zip fallback with SHA256 |
| BoolQ run > 6 h on M4 Max | Medium | Low | Move that run to RunPod; budget slack absorbs |
| Gumbel-Softmax training instability | Medium | High | Temperature annealing, fall back to straight-through, log grad norms |
| RunPod pod crashes mid-run | Low | Medium | Checkpoint every epoch to network volume |
| No pilot config passes accuracy-parity gate | Low | High | Fallback config (λ=0.5 each), report as negative finding |
| Budget overrun on RunPod | Medium | High | Wall-clock caps, auto-stop, monitor every session |

---

## Quick-Resume Guide (if session crashes)

1. Read this file from the top. Find the first unchecked checkbox in §Checkpoint Status.
2. Read the corresponding Phase section for tasks and restart commands.
3. Check `notes/progress_tracker.md` for any partial progress notes.
4. Check `mlflow.db` for any completed runs (avoid re-running).
5. Run the restart command in that phase.
6. Update checkboxes as you complete work.
7. Append to §Deviations from Plan if anything changes.
