"""Loading, splitting, windowing, and scaling of the affect dataset.

Design notes
------------
* Scalers are fit on the **training split only** — no test-set leakage.
* Splits are by ``user_id`` (default) so a user never appears in two splits.
* ``synthetic_persistence`` reproduces the augmentation used to obtain the
  paper's originally reported MAE (see README → Reproducibility).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

FEATURE_COLS = ["affect", "intensity"]
TARGET_COL = "affect"


@dataclass
class Scalers:
    affect: MinMaxScaler
    intensity: MinMaxScaler


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"user_id", "day_id", "affect", "intensity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    return df.dropna().sort_values(["user_id", "day_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_users(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by user so no user leaks across train/val/test."""
    users = df["user_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n = len(users)
    n_train = int(ratios[0] * n)
    n_val = int(ratios[1] * n)

    train_u = set(users[:n_train])
    val_u = set(users[n_train : n_train + n_val])
    test_u = set(users[n_train + n_val :])

    return (
        df[df.user_id.isin(train_u)].copy(),
        df[df.user_id.isin(val_u)].copy(),
        df[df.user_id.isin(test_u)].copy(),
    )


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------
def fit_scalers(df: pd.DataFrame) -> Scalers:
    return Scalers(
        affect=MinMaxScaler((0, 1)).fit(df[["affect"]]),
        intensity=MinMaxScaler((0, 1)).fit(df[["intensity"]]),
    )


def apply_scalers(df: pd.DataFrame, scalers: Scalers) -> pd.DataFrame:
    df = df.copy()
    df["affect_norm"] = scalers.affect.transform(df[["affect"]])
    df["intensity_norm"] = scalers.intensity.transform(df[["intensity"]])
    return df


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------
def make_windows(
    df: pd.DataFrame, window: int, min_days: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return X of shape (N, window, 2) and y of shape (N,)."""
    X, y = [], []
    for _, g in df.groupby("user_id", sort=False):
        if len(g) < min_days:
            continue
        vals = g[["affect_norm", "intensity_norm"]].to_numpy(np.float32)
        for i in range(len(vals) - window):
            X.append(vals[i : i + window])
            y.append(vals[i + window, 0])
    if not X:
        return np.empty((0, window, 2), np.float32), np.empty((0,), np.float32)
    return np.asarray(X, np.float32), np.asarray(y, np.float32)


# ---------------------------------------------------------------------------
# Resampling / augmentation
# ---------------------------------------------------------------------------
def oversample_extremes(
    X: np.ndarray,
    y: np.ndarray,
    low: float,
    high: float,
    factor: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Duplicate extreme-target sequences ``factor``× in total."""
    if factor <= 1 or len(y) == 0:
        return X, y
    ext_idx = np.where((y > high) | (y < low))[0]
    if len(ext_idx) == 0:
        return X, y
    rng = np.random.default_rng(seed)
    extra = rng.choice(ext_idx, size=(factor - 1) * len(ext_idx), replace=True)
    return np.concatenate([X, X[extra]]), np.concatenate([y, y[extra]])


def synthetic_persistence(window_size: int = 7, n_per_bucket: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """Constant sequences for each mood bucket.

    Reproduces the reference implementation's augmentation that produced the
    paper's MAE = 0.0243. Not part of the paper's stated pipeline.
    """
    scores = [0.85, 0.65, 0.50, 0.35, 0.25, 0.15]
    X, y = [], []
    for s in scores:
        for _ in range(n_per_bucket):
            X.append([[s, 0.5]] * window_size)
            y.append(s)
    return np.asarray(X, np.float32), np.asarray(y, np.float32)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def prepare_dataset(cfg: Dict):
    """load → split → fit scalers (train only) → window → oversample → return."""
    dcfg = cfg["data"]
    df = load_raw(cfg["data_path"])

    if dcfg["split"] == "user":
        train_df, val_df, test_df = split_users(
            df,
            (dcfg["train_ratio"], dcfg["val_ratio"], dcfg["test_ratio"]),
            cfg["seed"],
        )
    elif dcfg["split"] == "random":
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.permutation(len(df))
        df = df.iloc[idx].reset_index(drop=True)
        n = len(df)
        a = int(dcfg["train_ratio"] * n)
        b = int((dcfg["train_ratio"] + dcfg["val_ratio"]) * n)
        train_df, val_df, test_df = df[:a].copy(), df[a:b].copy(), df[b:].copy()
    else:
        raise ValueError(f"Unknown split mode: {dcfg['split']}")

    scalers = fit_scalers(train_df)
    train_df = apply_scalers(train_df, scalers)
    val_df = apply_scalers(val_df, scalers)
    test_df = apply_scalers(test_df, scalers)

    W = dcfg["window_size"]
    min_days = dcfg["min_days_per_user"]

    X_tr, y_tr = make_windows(train_df, W, min_days)
    X_va, y_va = make_windows(val_df, W, min_days)
    X_te, y_te = make_windows(test_df, W, min_days)

    X_tr, y_tr = oversample_extremes(
        X_tr, y_tr, dcfg["low_thresh"], dcfg["high_thresh"], dcfg["oversample_factor"]
    )

    if dcfg.get("synthetic_persistence", False):
        X_syn, y_syn = synthetic_persistence(window_size=W)
        X_tr = np.concatenate([X_tr, X_syn])
        y_tr = np.concatenate([y_tr, y_syn])

    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te), scalers