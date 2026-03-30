"""
model.py
--------
Variational Autoencoder for log event-sequence embedding.

Architecture
~~~~~~~~~~~~
- **Encoder**: two stacked LSTM layers with dropout → (z_mean, z_log_var, z)
- **Decoder**: RepeatVector + two stacked LSTM layers with dropout → logits
- **Loss**: binary cross-entropy reconstruction loss + KL-divergence regulariser,
  weighted by ``alpha``.
"""

from __future__ import annotations

import os
import random
from typing import Optional, Literal

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import backend as K


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility."""
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# Custom Keras layers
# ---------------------------------------------------------------------------

class Bernoulli(layers.Layer):
    """Element-wise Bernoulli probability mass function.

    Returns *p* where *x* == 1, ``1 - p`` where *x* == 0, and 0 elsewhere.
    """

    def call(self, x: tf.Tensor, p: tf.Tensor) -> tf.Tensor:  # type: ignore[override]
        return tf.where(x == 1.0, p, tf.where(x == 0.0, 1.0 - p, 0.0))


class Sampling(layers.Layer):
    """Reparameterisation trick: sample *z* ~ N(z_mean, exp(0.5 * z_log_var))."""

    def call(self, params: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:  # type: ignore[override]
        z_mean, z_log_var = params
        epsilon = K.random_normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder(layers.Layer):
    """Map an input sequence to the latent Gaussian parameters (z_mean, z_log_var, z).

    Parameters
    ----------
    units:
        Dimensionality of the latent space *z*.
    states:
        Number of units in the first (outer) LSTM layer.  The second
        (inner) layer uses ``states // 2`` units.
    dropout_rate:
        Dropout probability applied after each LSTM layer.
    """

    def __init__(
        self,
        units: int,
        states: int,
        dropout_rate: float = 0.2,
        name: str = "encoder",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.z_units = units
        self.h_states = states
        self.h2_states = states // 2
        self.dropout_rate = dropout_rate

        self.lstm_1 = layers.LSTM(self.h_states, return_sequences=True)
        self.dropout_1 = layers.Dropout(dropout_rate)
        self.lstm_2 = layers.LSTM(self.h2_states, return_sequences=False)
        self.dropout_2 = layers.Dropout(dropout_rate)
        self.linear_mean = layers.Dense(self.z_units)
        self.linear_log_var = layers.Dense(self.z_units)
        self.sampling = Sampling()

    def call(self, inputs: tf.Tensor, training: bool = False) -> tuple:  # type: ignore[override]
        x = self.lstm_1(inputs)
        x = self.dropout_1(x, training=training)
        x = self.lstm_2(x)
        x = self.dropout_2(x, training=training)
        z_mean = self.linear_mean(x)
        z_log_var = self.linear_log_var(x)
        z = self.sampling((z_mean, z_log_var))
        return z_mean, z_log_var, z

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "units": self.z_units,
            "states": self.h_states,
            "dropout_rate": self.dropout_rate,
        }


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(layers.Layer):
    """Reconstruct a sequence from the latent vector *z*.

    Parameters
    ----------
    features:
        Vocabulary size / number of output features per time step.
    sequence_length:
        Number of time steps to reconstruct.
    states:
        Number of units in the first LSTM layer.  The second uses
        ``states // 2`` units.
    dropout_rate:
        Dropout probability applied after each LSTM layer.
    """

    def __init__(
        self,
        features: int,
        sequence_length: int,
        states: int,
        dropout_rate: float = 0.2,
        name: str = "decoder",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.x_units = features
        self.sequence_len = sequence_length
        self.h_states = states
        self.h2_states = states // 2
        self.dropout_rate = dropout_rate

        self.repeat_z = layers.RepeatVector(self.sequence_len)
        # Note: layers are applied in order repeat → lstm_1 → dropout_1 → lstm_2 → dropout_2 → logits
        self.lstm_1 = layers.LSTM(self.h2_states, return_sequences=True)
        self.dropout_1 = layers.Dropout(dropout_rate)
        self.lstm_2 = layers.LSTM(self.h_states, return_sequences=True)
        self.dropout_2 = layers.Dropout(dropout_rate)
        self.logits = layers.TimeDistributed(layers.Dense(self.x_units, activation=None))

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:  # type: ignore[override]
        x = self.repeat_z(inputs)
        x = self.lstm_1(x)
        x = self.dropout_1(x, training=training)
        x = self.lstm_2(x)
        x = self.dropout_2(x, training=training)
        return self.logits(x)

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "features": self.x_units,
            "sequence_length": self.sequence_len,
            "states": self.h_states,
            "dropout_rate": self.dropout_rate,
        }


# ---------------------------------------------------------------------------
# Variational Autoencoder
# ---------------------------------------------------------------------------

class VariationalAutoencoder(keras.Model):
    """LSTM-based Variational Autoencoder for log event-sequence embedding.

    Parameters
    ----------
    features:
        Vocabulary size (one-hot dimension).
    sequence_length:
        Number of time steps per input window.
    states:
        LSTM hidden-state size for the outer layer.
    units:
        Latent-space dimensionality.
    alpha:
        KL-divergence loss weight.  Typical range: 0.1 – 0.5.
    dropout_rate:
        Dropout applied after each LSTM layer in encoder and decoder.
    """

    def __init__(
        self,
        features: int,
        sequence_length: int,
        states: int,
        units: int,
        alpha: float = 0.1,
        dropout_rate: float = 0.2,
        name: str = "variational_autoencoder",
        **kwargs,
    ):
        if not all([features, sequence_length, states, units]):
            raise ValueError(
                "Must specify positive integers for features, sequence_length, "
                "states, and units."
            )
        super().__init__(name=name, **kwargs)
        self.x_units = features
        self.sequence_len = sequence_length
        self.h_states = states
        self.z_units = units
        self.alpha = alpha
        self.dropout_rate = dropout_rate

        self.encoder = Encoder(units=self.z_units, states=self.h_states, dropout_rate=dropout_rate)
        self.decoder = Decoder(
            features=self.x_units,
            sequence_length=self.sequence_len,
            states=self.h_states,
            dropout_rate=dropout_rate,
        )
        self._bernoulli = Bernoulli()

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _vae_loss(self, x_batch: tf.Tensor, x_logit: tf.Tensor) -> tf.Tensor:
        """ELBO loss: negative log-likelihood + KL divergence."""
        xentr = tf.nn.sigmoid_cross_entropy_with_logits(logits=x_logit, labels=x_batch)
        llik_xz = -tf.reduce_sum(xentr, axis=[1, 2])
        z_mean, z_log_var, _ = self.encoder(x_batch, training=False)
        kl = -0.5 * self.alpha * K.sum(
            1.0 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1
        )
        return -tf.reduce_mean(llik_xz - kl)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:  # type: ignore[override]
        _, _, z = self.encoder(inputs, training=training)
        x_logits = self.decoder(z, training=training)
        loss = self._vae_loss(inputs, x_logits)
        self.add_loss(loss)
        return x_logits

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def encode(
        self,
        x_batch: tf.Tensor,
        output_type: Optional[Literal["mean", "log_var", "sample"]] = "sample",
    ) -> tf.Tensor:
        """Return encoder output for *x_batch*.

        Parameters
        ----------
        x_batch:
            Input tensor of shape ``(batch, seq_len, vocab_size)``.
        output_type:
            ``"mean"``    → z_mean
            ``"log_var"`` → z_log_var
            ``"sample"``  → sampled z  (default)
        """
        z_mean, z_log_var, z = self.encoder(x_batch, training=False)
        if output_type == "mean":
            return z_mean
        if output_type == "log_var":
            return z_log_var
        return z

    def reconstruct(self, x_batch: tf.Tensor, as_probs: bool = False) -> tf.Tensor:
        """Return decoder reconstruction for *x_batch*.

        Parameters
        ----------
        x_batch:
            Input tensor.
        as_probs:
            If ``True``, apply sigmoid and return probabilities; otherwise
            return raw logits.
        """
        logits = self(x_batch, training=False)
        return tf.sigmoid(logits) if as_probs else logits

    def reconstruction_prob(
        self,
        x_batch: tf.Tensor,
        L: int = 100,
        group_by: Optional[Literal["time_step", "input_feature"]] = None,
    ) -> tf.Tensor:
        """Monte-Carlo estimate of the per-element reconstruction probability.

        Parameters
        ----------
        x_batch:
            Input tensor.  Keep ``batch_size`` small (≤ 100) to avoid OOM.
        L:
            Number of Monte-Carlo samples.
        group_by:
            ``"time_step"``    → mean over features → shape (batch, seq_len)
            ``"input_feature"``→ mean over time     → shape (batch, vocab)
            ``None``           → no reduction       → shape (batch, seq_len, vocab)
        """
        reconstruct_prob = tf.zeros(tf.shape(x_batch), dtype=tf.float32)
        for _ in range(L):
            xrec_prob = tf.sigmoid(self(x_batch, training=False))
            reconstruct_prob = reconstruct_prob + self._bernoulli(x_batch, xrec_prob)
        result = tf.divide(reconstruct_prob, tf.cast(L, tf.float32))

        if group_by == "time_step":
            return tf.reduce_mean(result, axis=-1)
        if group_by == "input_feature":
            return tf.reduce_mean(result, axis=-2)
        return result

    def anomaly_scores(
        self, x_batch: tf.Tensor, L: int = 100
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """Monte-Carlo KL and JS divergence anomaly scores.

        Parameters
        ----------
        x_batch:
            Input tensor of shape ``(batch, seq_len, vocab_size)``.
        L:
            Number of Monte-Carlo samples.

        Returns
        -------
        anomaly_score_kl : tf.Tensor  shape ``(batch, seq_len)``
        anomaly_score_js : tf.Tensor  shape ``(batch, seq_len)``
        """
        batch_shape = tf.shape(x_batch)[:2]  # (batch, seq_len)
        kl_fn = tf.keras.losses.KLDivergence(reduction=tf.keras.losses.Reduction.NONE)

        anom_score_kl = tf.zeros(batch_shape, dtype=tf.float32)
        anom_score_js = tf.zeros(batch_shape, dtype=tf.float32)

        for _ in range(L):
            xrec_prob = tf.sigmoid(self(x_batch, training=False))
            # Normalise along vocab axis to form proper probability distributions
            xrec_norm = xrec_prob / (tf.reduce_sum(xrec_prob, axis=-1, keepdims=True) + K.epsilon())
            x_norm = x_batch / (tf.reduce_sum(x_batch, axis=-1, keepdims=True) + K.epsilon())

            score_kl = kl_fn(x_norm, xrec_norm)
            means = 0.5 * (x_norm + xrec_norm)
            score_js = 0.5 * kl_fn(x_norm, means) + 0.5 * kl_fn(xrec_norm, means)

            anom_score_kl = anom_score_kl + score_kl
            anom_score_js = anom_score_js + score_js

        return (
            tf.divide(anom_score_kl, tf.cast(L, tf.float32)),
            tf.divide(anom_score_js, tf.cast(L, tf.float32)),
        )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def accuracy_metric(self, x: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
        """Element-wise reconstruction accuracy."""
        probs = tf.sigmoid(logits)
        x_pred = tf.cast(probs > 0.5, tf.float32)
        x_eq = tf.cast(x == x_pred, tf.float32)
        total = tf.cast(tf.size(x), tf.float32)
        return tf.reduce_sum(x_eq) / (total + K.epsilon())

    def f1_metric(self, x: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
        """Element-wise F1 score between ground-truth and reconstruction."""
        probs = tf.sigmoid(logits)
        x_pred = tf.cast(probs > 0.5, tf.float32)

        tp = K.sum(K.round(K.clip(x * x_pred, 0, 1)))
        positives = K.sum(K.round(K.clip(x, 0, 1)))
        pred_positives = K.sum(K.round(K.clip(x_pred, 0, 1)))

        recall = tp / (positives + K.epsilon())
        precision = tp / (pred_positives + K.epsilon())
        return 2.0 * (precision * recall) / (precision + recall + K.epsilon())

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "features": self.x_units,
            "sequence_length": self.sequence_len,
            "states": self.h_states,
            "units": self.z_units,
            "alpha": self.alpha,
            "dropout_rate": self.dropout_rate,
        }

    @classmethod
    def from_config(cls, config: dict) -> "VariationalAutoencoder":
        return cls(**config)


# ---------------------------------------------------------------------------
# Standalone loss (for external evaluation loops)
# ---------------------------------------------------------------------------

class VAELoss(keras.losses.Loss):
    """Standalone ELBO loss callable for use in custom evaluation loops.

    Parameters
    ----------
    model:
        The ``VariationalAutoencoder`` instance whose encoder is used to
        compute the KL term.
    alpha:
        KL-divergence weight.
    """

    def __init__(
        self,
        vae_model: VariationalAutoencoder,
        alpha: float = 0.1,
        name: str = "vae_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self._vae_model = vae_model
        self.alpha = alpha

    def call(self, x_batch: tf.Tensor, x_logit: tf.Tensor) -> tf.Tensor:
        xentr = tf.nn.sigmoid_cross_entropy_with_logits(labels=x_batch, logits=x_logit)
        llik_xz = -tf.reduce_sum(xentr, axis=[1, 2])
        z_mean, z_log_var, _ = self._vae_model.encoder(x_batch, training=False)
        kl = -0.5 * self.alpha * K.sum(
            1.0 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1
        )
        return -tf.reduce_mean(llik_xz - kl)

    def get_config(self) -> dict:
        return {**super().get_config(), "alpha": self.alpha}
