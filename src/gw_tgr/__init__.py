"""Coherent multi-detector GW Bayesian inference and Tests of GR."""

from pathlib import Path
import yaml

__version__ = "0.1.0"


def load_config(config_path: str | Path) -> dict:
    """Load an event YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
