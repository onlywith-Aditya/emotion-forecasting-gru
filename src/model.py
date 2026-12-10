"""GRU architecture — Section III.C.3 of the paper."""
from __future__ import annotations

import tensorflow as tf


def build_model(
    window_size: int = 7,
    n_features: int = 2,
    units: int = 64,
    dropout: float = 0.2,
    dense_1: int = 32,
    dense_2: int = 16,
) -> tf.keras.Model:
    """Two-layer GRU + BatchNorm + Dropout + Dense head (sigmoid output)."""
    inp = tf.keras.Input(shape=(window_size, n_features), name="seq")

    x = tf.keras.layers.GRU(units, activation="tanh", return_sequences=True, name="gru1")(inp)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.Dropout(dropout, name="drop1")(x)

    x = tf.keras.layers.GRU(units // 2, activation="tanh", return_sequences=False, name="gru2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.Dropout(dropout, name="drop2")(x)

    x = tf.keras.layers.Dense(dense_1, activation="relu", name="fc1")(x)
    x = tf.keras.layers.Dropout(dropout, name="drop3")(x)
    x = tf.keras.layers.Dense(dense_2, activation="relu", name="fc2")(x)

    out = tf.keras.layers.Dense(1, activation="sigmoid", name="affect")(x)
    return tf.keras.Model(inp, out, name="gru_affect")