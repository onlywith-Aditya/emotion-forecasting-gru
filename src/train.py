"""Train the GRU and save model, scalers, and metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import ensure_dir, load_config, set_seeds
from .data import prepare_dataset
from .losses import WeightedMAE
from .model import build_model


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seeds(cfg["seed"])
    out = ensure_dir(cfg["results_dir"])

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te), scalers = prepare_dataset(cfg)
    print(f"windows: train={len(X_tr)} val={len(X_va)} test={len(X_te)}")

    if len(X_tr) == 0 or len(X_te) == 0:
        raise RuntimeError(
            "No windows produced — check `min_days_per_user` or dataset size."
        )

    mcfg, tcfg, lcfg, dcfg = cfg["model"], cfg["train"], cfg["loss"], cfg["data"]

    model = build_model(
        window_size=dcfg["window_size"],
        n_features=X_tr.shape[-1],
        units=mcfg["units"],
        dropout=mcfg["dropout"],
        dense_1=mcfg["dense_1"],
        dense_2=mcfg["dense_2"],
    )
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=tcfg["learning_rate"], clipnorm=tcfg["clip_norm"]
        ),
        loss=WeightedMAE(
            low_thresh=dcfg["low_thresh"],
            high_thresh=dcfg["high_thresh"],
            low_w=lcfg["low_weight"],
            high_w=lcfg["high_weight"],
        ),
        metrics=["mae"],
    )

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=tcfg["epochs"],
        batch_size=tcfg["batch_size"],
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=tcfg["early_stopping_patience"],
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=tcfg["lr_plateau_factor"],
                patience=tcfg["lr_plateau_patience"],
                min_lr=1e-6,
            ),
        ],
        verbose=2,
    )

    y_pred = model.predict(X_te, verbose=0).flatten()
    metrics = {
        "mae":  float(mean_absolute_error(y_te, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "r2":   float(r2_score(y_te, y_pred)),
        "n_test": int(len(y_te)),
        "n_train": int(len(y_tr)),
    }
    print(json.dumps(metrics, indent=2))

    model.save(out / "model.keras")
    joblib.dump(scalers, out / "scaler.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(
        {k: [float(x) for x in v] for k, v in history.history.items()}, indent=2
    ))
    print(f"Saved artefacts to {out.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    main(p.parse_args().config)