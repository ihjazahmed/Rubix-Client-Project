"""
main.py - run the complete forecasting pipeline with one command.

    python main.py                 # full run: all 8 models (needs every library in requirements.txt)
    python main.py --quick         # quick check: baselines only (Naive, Moving average, SBA), a few minutes
    python main.py --no-report     # skip the PDF report

Outputs: models/, outputs/, outputs/figures/, reports/ (see README.md).
"""

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")           # draw charts to files only (no windows) when run from a terminal

from src.config import load_config          # noqa: E402
from src.pipeline import ALL_STEPS, step_01_setup, step_13_report   # noqa: E402
from src.utils import print_header          # noqa: E402

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description="Spare-parts demand forecasting pipeline")
    parser.add_argument("--quick", action="store_true", help="run only the fast baseline models")
    parser.add_argument("--no-report", action="store_true", help="do not build the PDF report")
    args = parser.parse_args()

    config = load_config()
    if args.quick:
        config["models"]["enabled"] = ["Naive", "Moving average (4 weeks)", "SBA"]
        print("QUICK MODE: only the baseline models are run. Use the full run for the final deliverables.")

    state = step_01_setup(config, show_figures=False)
    steps = [s for s in ALL_STEPS if not (args.no_report and s is step_13_report)]
    for step in steps:
        print_header(step.__name__.replace("_", " ").upper())
        state = step(state)
    print("\nDone. All consistency checks passed.")


if __name__ == "__main__":
    main()
