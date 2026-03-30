"""
dataset.py
----------
Helpers for building one-hot-encoded ``tf.data.Dataset`` objects from raw
integer-coded sequence arrays.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def build_tf_dataset(
    array: np.ndarray,
    vocab_size: int,
    batch_size: int,
    shuffle: bool = False,
    drop_remainder: bool = False,
    buffer_size: int = 1024,
    seed: int | None = None,
) -> tf.data.Dataset:
    """Convert an integer-coded sequence array into a batched, one-hot dataset.

    Parameters
    ----------
    array:
        Integer array of shape ``(n_samples, sequence_length, 1)`` or
        ``(n_samples, sequence_length)``.
    vocab_size:
        Number of distinct token classes (one-hot dimension).
    batch_size:
        Mini-batch size.
    shuffle:
        Whether to shuffle the dataset.  Use ``True`` for training,
        ``False`` for evaluation / inference.
    drop_remainder:
        Drop the last incomplete batch.  Required when downstream code
        assumes a fixed batch size.
    buffer_size:
        Shuffle buffer size (only relevant when ``shuffle=True``).
    seed:
        Optional random seed for shuffling.

    Returns
    -------
    tf.data.Dataset
        Each element has shape ``(batch_size, sequence_length, vocab_size)``.
    """
    # Ensure shape is (n, seq_len, 1) before one-hot encoding
    if array.ndim == 2:
        array = array[..., np.newaxis]

    encoded = tf.squeeze(tf.one_hot(array, vocab_size), axis=2)
    ds = tf.data.Dataset.from_tensor_slices(encoded)

    if shuffle:
        ds = ds.shuffle(buffer_size=buffer_size, seed=seed)

    ds = ds.batch(batch_size, drop_remainder=drop_remainder)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
