"""
evaluate.py
-----------
Helpers for evaluating VAE reconstruction quality across train / test splits.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import tensorflow as tf
from tensorflow import keras


def evaluate_reconstruction(
    model: keras.Model,
    dataset: tf.data.Dataset,
    loss_fn: keras.losses.Loss,
    acc_metric: keras.metrics.Metric | None = None,
) -> dict[str, float]:
    """Iterate *dataset* and return mean loss (and optionally accuracy).

    Parameters
    ----------
    model:
        Fitted ``VariationalAutoencoder``.
    dataset:
        Batched ``tf.data.Dataset`` (no shuffle).
    loss_fn:
        A ``VAELoss`` instance (or any ``keras.losses.Loss``).
    acc_metric:
        Optional ``keras.metrics.Metric``.  When provided the result is
        included under the key ``"accuracy"``.

    Returns
    -------
    dict with keys ``"loss"`` and optionally ``"accuracy"``.
    """
    batch_losses: list[float] = []

    for x_batch in dataset:
        x_logit = model(x_batch, training=False)
        loss = loss_fn(x_batch, x_logit)
        batch_losses.append(float(loss.numpy()))
        if acc_metric is not None:
            acc_metric.update_state(x_batch, x_logit)

    result: dict[str, float] = {"loss": float(np.mean(batch_losses))}
    if acc_metric is not None:
        result["accuracy"] = float(acc_metric.result().numpy())
        acc_metric.reset_state()

    return result
