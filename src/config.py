"""Configuration loading, seed fixing, and path helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import tensorflow as tf
import yaml


def set_seeds(seed: int = 42) -> None:
    """Make a run reproducible across Python, NumPy and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file and return it as a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path)
    return cfg


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing; return Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path