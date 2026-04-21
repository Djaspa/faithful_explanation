#!/usr/bin/env bash
# reproduce.sh — Smoke reproduction on MovieReviews (single seed, RoBERTa-base).
# Run from repo root after `uv sync`.
#
# Usage:
#   bash scripts/reproduce.sh
#
# Requirements:
#   - Python 3.10+, uv installed
#   - GPU (CUDA or MPS) recommended; CPU works but slow
#
# This script trains all 4 methods on MovieReviews with seed 42,
# evaluates them, and exports figures/tables. It is NOT the full
# experiment (24 cells × 2 seeds); it verifies the pipeline works.

set -euo pipefail

export OMP_NUM_THREADS=4
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "=== Step 1/6: Install dependencies ==="
uv sync

echo "=== Step 2/6: Run tests ==="
uv run pytest -x -q

echo "=== Step 3/6: Train B0 (vanilla) on Movies/RoBERTa seed 42 ==="
uv run python scripts/run_main.py --dataset movies --method b0 --backbone roberta --seed 42

echo "=== Step 4/6: Train B1 (supervised rationale) on Movies/RoBERTa seed 42 ==="
uv run python scripts/run_main.py --dataset movies --method b1 --backbone roberta --seed 42

echo "=== Step 5/6: Train B2 (FRESH-lite) on Movies/RoBERTa seed 42 ==="
uv run python scripts/run_main.py --dataset movies --method b2 --backbone roberta --seed 42

echo "=== Step 6/6: Train Novel method on Movies/RoBERTa seed 42 ==="
uv run python scripts/run_main.py --dataset movies --method novel --backbone roberta --seed 42

echo "=== Evaluation ==="
uv run python scripts/eval_quick.py

echo "=== Export figures and tables ==="
uv run python scripts/export_figures.py
uv run python scripts/export_latex_tables.py

echo "=== Done. Check outputs/ for results. ==="
