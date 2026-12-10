"""Single-sequence inference: 7 days of raw (affect, intensity) → next-day affect."""
from __future__ import annotations

from typing import List, Optional, Tuple

import joblib
import numpy as np
import tensorflow as tf

from .losses import WeightedMAE

DEFAULT_MODEL = "results/model.keras"
DEFAULT_SCALER = "results/scaler.joblib"


def load(model_path: str = DEFAULT_MODEL, scaler_path: str = DEFAULT_SCALER):
    model = tf.keras.models.load_model(
        model_path, custom_objects={"WeightedMAE": WeightedMAE}
    )
    scalers = joblib.load(scaler_path)
    return model, scalers


def predict_next_affect(
    seq: List[Tuple[float, float]],
    model=None,
    scalers=None,
) -> float:
    """seq: list of 7 (affect_raw, intensity_raw) tuples.

    Returns the predicted affect in the *original* (un-normalised) scale.
    """
    if len(seq) != 7:
        raise ValueError(f"Expected 7 days, got {len(seq)}.")
    if model is None or scalers is None:
        model, scalers = load()

    arr = np.asarray(seq, np.float32)
    a = scalers.affect.transform(arr[:, [0]])
    i = scalers.intensity.transform(arr[:, [1]])
    x = np.concatenate([a, i], axis=1)[None, ...]  # (1, 7, 2)

    pred_norm = float(model.predict(x, verbose=0)[0, 0])
    pred_raw = scalers.affect.inverse_transform([[pred_norm]])[0, 0]
    return float(pred_raw)