"""CLI dispatcher for the faithful-explanations project.

Usage:
    python main.py train       # Run main training (scripts/run_main.py)
    python main.py eval        # Run evaluation (scripts/eval_quick.py)
    python main.py causal      # Run causal tests (scripts/run_causal.py)
    python main.py bootstrap   # Run bootstrap CIs (scripts/bootstrap_ci.py)
    python main.py tables      # Export LaTeX tables (scripts/export_latex_tables.py)
    python main.py figures     # Export figures (scripts/export_figures.py)
"""

import runpy
import sys

COMMANDS = {
    "train": "scripts.run_main",
    "eval": "scripts.eval_quick",
    "causal": "scripts.run_causal",
    "bootstrap": "scripts.bootstrap_ci",
    "tables": "scripts.export_latex_tables",
    "figures": "scripts.export_figures",
    "pilot": "scripts.run_pilot_sweep",
    "qualitative": "scripts.qualitative_analysis",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        print(f"\nAvailable commands: {', '.join(sorted(COMMANDS))}")
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}")
        print(f"Available: {', '.join(sorted(COMMANDS))}")
        sys.exit(1)

    sys.argv = sys.argv[1:]  # shift so script sees its own args
    runpy.run_module(COMMANDS[cmd], run_name="__main__")


if __name__ == "__main__":
    main()
