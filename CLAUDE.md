# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Thesis: Faithful In-Context Explanations**

A novel training method to close the gap between model accuracy and explanation faithfulness. State-of-the-art models achieve strong answer accuracy but only moderate explanation sufficiency (a faithfulness measure); this work targets that gap directly.

## Language & Environment

- Python 3.10+
- Package & environment management: [uv](https://docs.astral.sh/uv/)

## Commands

```bash
# Create venv and install dependencies
uv sync

# Add a dependency
uv add <package>

# Add a dev dependency
uv add --dev <package>

# Run all tests
uv run pytest

# Run a single test
uv run pytest tests/test_file.py::test_name

# Lint
uv run ruff check .

# Format
uv run black .

# Type check
uv run mypy src/
```

## Project Structure

```
src/               # Main package source
tests/             # Test suite
notebooks/         # Experiment notebooks
configs/           # Training/experiment configs
scripts/           # CLI scripts (training, evaluation)
notes/             # Research notes, literature reviews, and knowledge tracking
papers/            # Downloaded reference papers (PDFs)
```

## Tools

- For deep research tasks (literature surveys, multi-source synthesis), use the **Parallel** MCP server (`web_search` and `web_fetch` tools) to search the web and extract content from URLs.

## Progress Tracking

After completing any work, log it in `notes/progress_tracker.md`. Each entry must include:
- **Date** (YYYY-MM-DD format)
- **Short task description** in bold
- **Summary of result** — what was done and the outcome

Append new entries under the latest date heading. Create a new date heading when the date changes.
