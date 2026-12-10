"""Weighted MAE loss (Eq. vii in the paper)."""
from __future__ import annotations

import tensorflow as tf


class WeightedMAE(tf.keras.losses.Loss):
    """MAE with per-sample weights that up-weight extreme affect targets.

    w_i = high_w  if y_i > high_thresh
    w_i = low_w   if y_i < low_thresh
    w_i = 1.0     otherwise
    """

    def __init__(
        self,
        low_thresh: float = 0.35,
        high_thresh: float = 0.65,
        low_w: float = 2.0,
        high_w: float = 3.0,
        **kwargs,
    ) -> None:
        super().__init__(name="weighted_mae", **kwargs)
        self.low_thresh = float(low_thresh)
        self.high_thresh = float(high_thresh)
        self.low_w = float(low_w)
        self.high_w = float(high_w)

    def call(self, y_true, y_pred):
        y_true = tf.squeeze(tf.cast(y_true, tf.float32), axis=-1)
        y_pred = tf.squeeze(tf.cast(y_pred, tf.float32), axis=-1)

        w = tf.ones_like(y_true)
        w = tf.where(y_true > self.high_thresh, tf.fill(tf.shape(y_true), self.high_w), w)
        w = tf.where(y_true < self.low_thresh, tf.fill(tf.shape(y_true), self.low_w), w)

        return tf.reduce_mean(w * tf.abs(y_true - y_pred))

    def get_config(self):
        return {
            "low_thresh": self.low_thresh,
            "high_thresh": self.high_thresh,
            "low_w": self.low_w,
            "high_w": self.high_w,
            "name": self.name,
        }