"""
preprocessing.py
----------------
Log message parsing and sliding-window sequence construction.
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

_RE_MESSAGE_CODE = re.compile(r"^\+?(CSQ[\w\d]+[IADE])")
_RE_QUEUE_MANAGER = re.compile(r"(?:\s|^)\?([A-Z0-9]{4})\s")


def extract_message_code(message: str) -> str:
    """Return the MQ message code embedded in *message*, or an empty string."""
    m = _RE_MESSAGE_CODE.search(str(message))
    return m.group(1) if m is not None else ""


def extract_queue_manager(message: str) -> Optional[str]:
    """Return the four-character queue-manager token embedded in *message*."""
    m = _RE_QUEUE_MANAGER.search(str(message))
    return m.group(1) if m is not None else None


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------

def create_sequence(
    data: pd.DataFrame,
    lookback: int,
    stride: int,
    id_col: str,
    y_col: str,
    x_cols: List[str],
    gap: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build overlapping fixed-length windows from a grouped time-series.

    Parameters
    ----------
    data:
        Input DataFrame, already sorted by ``id_col`` and timestamp.
    lookback:
        Number of time steps in each window.
    stride:
        Step size between consecutive windows.
    id_col:
        Column used to group independent series (e.g. ``'queue_manager'``).
    y_col:
        Target column to extract labels from.
    x_cols:
        Feature columns to include in each window.
    gap:
        Offset between the end of a window and the label position.
        A negative gap of ``-1`` means the label aligns with the last step of
        the window (useful for unsupervised/reconstruction tasks).

    Returns
    -------
    X : np.ndarray of shape ``(n_windows, lookback, len(x_cols))``
    y : np.ndarray of shape ``(n_windows,)``
    """
    X_data: List[np.ndarray] = []
    y_data: List[np.ndarray] = []

    for group_id in data[id_col].unique():
        group = data[data[id_col] == group_id]
        y_j = group[y_col].values
        X_j = group[x_cols].values

        label_slice = y_j[lookback + gap : len(y_j) : stride]
        y_data.append(label_slice.astype(np.float32))

        for i in range(lookback, len(X_j) - gap, stride):
            X_data.append(X_j[i - lookback : i].astype(np.float32))

    if not X_data:
        raise ValueError(
            "No windows were created. Check that `lookback` is smaller than "
            "the shortest series in the data."
        )

    return np.stack(X_data, axis=0), np.concatenate(y_data)
