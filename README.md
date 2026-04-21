# Closing the Accuracy-Faithfulness Gap

Training-time faithfulness regularization on the ERASER benchmark.

A novel multi-objective loss (sufficiency + comprehensiveness + sparsity + contiguity) with a differentiable Gumbel-Softmax rationale extractor, requiring no gold rationale annotations. Evaluated on MovieReviews and BoolQ with RoBERTa-base and Qwen2.5-0.5B+LoRA.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (package manager)
- GPU: NVIDIA CUDA (tested RTX 3090, CUDA 12.x) or Apple Silicon MPS
- For thesis PDF build: BasicTeX / TeX Live with `latexmk` and `biber`

### LaTeX packages (install once)

```bash
sudo tlmgr install latexmk collection-fontsrecommended collection-latexrecommended \
  biber biblatex multirow siunitx algorithms algorithmicx listings mathtools bm cleveref
```

## Quickstart

```bash
# Install dependencies
uv sync

# Run tests
uv run pytest

# Lint & format
uv run ruff check .
uv run black .

# Type check
uv run mypy src/
```

## Project Structure

```
src/                  # Core package (models, losses, evaluation, training)
scripts/              # CLI scripts for training, evaluation, and export
configs/              # Hydra/YAML training configs
tests/                # Test suite
notes/                # Research notes and experiment reports
  experiment-plan.md  # Full experiment design (Phases 0-9)
  experiment-report.md # Results report v0.6 (frozen source of truth)
papers/               # Reference PDFs
outputs/              # Evaluation results, figures, tables (generated)
thesis_wip.tex        # LaTeX thesis source
references.bib        # BibLaTeX bibliography
```

## Reproduction

### Phase 5: Pilot sweep (MovieReviews / RoBERTa-base)

```bash
uv run python scripts/run_pilot_sweep.py
```

### Phase 6: Main training (all 24 cells)

```bash
uv run python scripts/run_main.py
```

### Phase 7: Evaluation

```bash
uv run python scripts/evaluate_all.py
uv run python scripts/bootstrap_ci.py
uv run python scripts/run_causal.py
uv run python scripts/qualitative_analysis.py
```

### Export figures and tables

```bash
uv run python scripts/export_figures.py
uv run python scripts/export_latex_tables.py
```

### Build thesis PDF

```bash
latexmk -pdf thesis_wip.tex
# Output: build/thesis_wip.pdf
```

## Key Results

On MovieReviews with Qwen2.5-0.5B+LoRA, the novel method achieves the best faithfulness balance among high-accuracy models:
- Sufficiency: 0.180 (9 pts better than vanilla baseline)
- Comprehensiveness: 0.264 (10 pts better than vanilla baseline)
- Accuracy: 91.2%

The method is backbone-dependent: RoBERTa shows a sufficiency-dominated collapse pattern. See `notes/experiment-report.md` for full results.

## Tested Environments

| Component | Training (RunPod) | Evaluation (local) |
|-----------|-------------------|--------------------|
| GPU | NVIDIA RTX 3090 (24 GB) | Apple Silicon MPS |
| OS | Ubuntu 22.04 | macOS 15 (Darwin 24.6.0, arm64) |
| Python | 3.10 | 3.10+ |
| PyTorch | 2.11.0 (CUDA 12.x) | 2.11.0 (MPS) |

Dependencies are pinned in `uv.lock`. Running `uv sync` reproduces the exact environment.

## Documentation

- **Experiment plan:** [`notes/experiment-plan.md`](notes/experiment-plan.md)
- **Experiment report (v0.6):** [`notes/experiment-report.md`](notes/experiment-report.md)
- **Research overview:** [`notes/research-overview.md`](notes/research-overview.md)
