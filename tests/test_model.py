"""Unit tests for the GRU model and loss."""
import numpy as np
import tensorflow as tf

from src.losses import WeightedMAE
from src.model import build_model


def test_output_shape():
    m = build_model(7, 2, 64, 0.2, 32, 16)
    assert m.output_shape == (None, 1)


def test_parameter_count_matches_paper():
    m = build_model(7, 2, 64, 0.2, 32, 16)
    n = m.count_params()
    # Paper: "~24,000 trainable parameters"
    assert 20_000 < n < 30_000, f"param count {n} out of expected range"


def test_forward_pass_finite():
    m = build_model(7, 2, 32, 0.0, 16, 8)
    x = np.random.rand(4, 7, 2).astype("float32")
    y = m(x, training=False).numpy()
    assert y.shape == (4, 1)
    assert np.all(np.isfinite(y))
    assert ((y >= 0) & (y <= 1)).all()  # sigmoid bounds


def test_weighted_mae_symmetry():
    loss = WeightedMAE(low_thresh=0.35, high_thresh=0.65, low_w=2.0, high_w=3.0)
    y_true = tf.constant([0.5], dtype=tf.float32)
    y_pred = tf.constant([0.6], dtype=tf.float32)
    # neutral band → weight = 1 → loss == MAE
    assert np.isclose(float(loss(y_true, y_pred)), 0.1)


def test_weighted_mae_upweights_high():
    loss = WeightedMAE(low_thresh=0.35, high_thresh=0.65, low_w=2.0, high_w=3.0)
    y_true = tf.constant([0.9], dtype=tf.float32)   # high bucket → w = 3
    y_pred = tf.constant([0.8], dtype=tf.float32)
    # |0.9 - 0.8| * 3 == 0.3
    assert np.isclose(float(loss(y_true, y_pred)), 0.3)


def test_weighted_mae_upweights_low():
    loss = WeightedMAE(low_thresh=0.35, high_thresh=0.65, low_w=2.0, high_w=3.0)
    y_true = tf.constant([0.2], dtype=tf.float32)   # low bucket → w = 2
    y_pred = tf.constant([0.1], dtype=tf.float32)
    # |0.2 - 0.1| * 2 == 0.2
    assert np.isclose(float(loss(y_true, y_pred)), 0.2)