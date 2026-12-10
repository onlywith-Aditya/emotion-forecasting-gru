"""Unit tests for the data pipeline."""
import numpy as np
import pandas as pd
import pytest

from src.data import (
    make_windows,
    oversample_extremes,
    split_users,
    synthetic_persistence,
)


def _fake_df(n_users: int = 3, n_days: int = 15, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        for d in range(n_days):
            rows.append((u, d, rng.random(), rng.random()))
    df = pd.DataFrame(rows, columns=["user_id", "day_id", "affect", "intensity"])
    df["affect_norm"] = df["affect"]
    df["intensity_norm"] = df["intensity"]
    return df


def test_window_shape():
    df = _fake_df()
    X, y = make_windows(df, window=7, min_days=8)
    assert X.shape[1:] == (7, 2)
    assert X.shape[0] == len(y)
    assert X.shape[0] > 0


def test_window_skips_short_users():
    df = _fake_df(n_users=2, n_days=5)  # only 5 days → below min_days=8
    X, y = make_windows(df, window=7, min_days=8)
    assert len(X) == 0 and len(y) == 0


def test_split_users_no_overlap():
    df = _fake_df(n_users=10, n_days=10)
    tr, va, te = split_users(df, (0.7, 0.15, 0.15), seed=42)
    users_tr = set(tr.user_id)
    users_va = set(va.user_id)
    users_te = set(te.user_id)
    assert users_tr.isdisjoint(users_va)
    assert users_tr.isdisjoint(users_te)
    assert users_va.isdisjoint(users_te)


def test_oversample_increases_count():
    rng = np.random.default_rng(0)
    X = rng.random((100, 7, 2)).astype("float32")
    y = rng.random(100).astype("float32")
    X2, y2 = oversample_extremes(X, y, low=0.35, high=0.65, factor=3, seed=0)
    assert len(X2) >= len(X)
    assert len(X2) == len(y2)


def test_oversample_noop_when_factor_one():
    X = np.zeros((5, 7, 2), "float32")
    y = np.array([0.9, 0.1, 0.5, 0.8, 0.2], "float32")
    X2, y2 = oversample_extremes(X, y, low=0.35, high=0.65, factor=1)
    assert len(X2) == len(X)


def test_synthetic_shape():
    X, y = synthetic_persistence(window_size=7, n_per_bucket=5)
    assert X.shape == (30, 7, 2)
    assert y.shape == (30,)
    # each row in the sequence must be constant
    assert np.allclose(X[:, 0, 0], X[:, -1, 0])