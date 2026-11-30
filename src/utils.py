"""
utils.py - small helpers used by several modules (saving files, figures, environment info).
"""

import hashlib
import importlib
import json
import logging
import platform
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Libraries used by the project. Optional ones (the heavy model libraries) may be missing;
# in that case the pipeline skips the model that needs it and reports it.
LIBRARIES = {
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib", "seaborn": "seaborn",
    "scipy": "scipy", "scikit-learn": "sklearn", "joblib": "joblib", "pyyaml": "yaml",
    "statsmodels": "statsmodels", "prophet": "prophet", "xgboost": "xgboost",
    "lightgbm": "lightgbm", "tensorflow": "tensorflow", "reportlab": "reportlab", "streamlit": "streamlit",
}


def is_installed(module_name):
    """True if the library can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def quiet_library_logs():
    """Prophet prints 'Importing plotly failed' when it is imported (plotly is only used for
    Prophet's own interactive charts, not in this project) and cmdstanpy prints two lines per fit.
    Silence both so the notebook stays readable."""
    for name in ["prophet", "cmdstanpy"]:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False


def environment_info():
    """Python version, operating system and the version of every library (or 'not installed')."""
    quiet_library_logs()
    versions = {}
    for name, module_name in LIBRARIES.items():
        try:
            versions[name] = getattr(importlib.import_module(module_name), "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "libraries": versions}


def file_md5(path):
    """MD5 checksum of a file - lets anyone confirm they use exactly the same data."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=str)


def save_figure(figure_dir, file_name, show=True):
    """Save the current matplotlib figure (high resolution) and show it in the notebook."""
    plt.tight_layout()
    plt.savefig(figure_dir / file_name, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def table_to_records(table, digits=4):
    """DataFrame -> list of dicts (used to store result tables in the JSON summary)."""
    return table.round(digits).reset_index().to_dict(orient="records")


def print_header(title):
    """Print a visible step title when the pipeline runs from the command line."""
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def show(table):
    """Display a table nicely in a notebook, or print it in a terminal."""
    try:
        from IPython.display import display
        display(table)
    except ImportError:
        with pd.option_context("display.max_columns", 30, "display.width", 180):
            print(table)
