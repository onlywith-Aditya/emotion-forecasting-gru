"""Compute GRU metrics + two baselines on the held-out test split."""
from __future__ import annotations

import argparse
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import load_config, set_seeds
from .data import prepare_dataset
from .losses import WeightedMAE


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seeds(cfg["seed"])

    (X_tr, y_tr), _, (X_te, y_te), _ = prepare_dataset(cfg)
    model = tf.keras.models.load_model(
        f"{cfg['results_dir']}/model.keras",
        custom_objects={"WeightedMAE": WeightedMAE},
    )

    y_gru = model.predict(X_te, verbose=0).flatten()
    y_mean = np.full_like(y_te, y_tr.mean())
    y_persist = X_te[:, -1, 0]  # last day's affect_norm = persistence baseline

    report = {
        "gru":     _metrics(y_te, y_gru),
        "mean":    _metrics(y_te, y_mean),
        "persist": _metrics(y_te, y_persist),
        "n_test":  int(len(y_te)),
    }
    print(json.dumps(report, indent=2))

    with open(f"{cfg['results_dir']}/baselines.json", "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    main(p.parse_args().config)