"""
config.py - loads config/config.yaml and builds the project paths.

Every other module receives the `config` dictionary from here, so no file path
or business assumption is hard-coded anywhere in the code.
"""

import os
from pathlib import Path

import yaml

# The project folder is the parent of the `src` folder. This works on Windows,
# Mac and Linux and does not depend on where the notebook or script is started.
PROJECT_DIR = Path(os.environ.get("PRCL_PROJECT_DIR", Path(__file__).resolve().parents[1])).resolve()
DEFAULT_CONFIG_PATH = PROJECT_DIR / "config" / "config.yaml"


def load_config(config_path=DEFAULT_CONFIG_PATH):
    """Read the YAML file and return it as a Python dictionary."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_paths(config):
    """Turn the relative paths in the config into absolute paths and create the output folders."""
    paths = {name: PROJECT_DIR / relative for name, relative in config["paths"].items()}
    for name in ["processed_dir", "outputs_dir", "figures_dir", "models_dir", "reports_dir"]:
        paths[name].mkdir(parents=True, exist_ok=True)
    paths["project_dir"] = PROJECT_DIR
    return paths
