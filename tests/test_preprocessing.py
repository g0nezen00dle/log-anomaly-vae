"""Unit tests for preprocessing utilities."""
import numpy as np
import pandas as pd
import pytest

from log_anomaly_vae.preprocessing import (
    extract_message_code,
    extract_queue_manager,
    create_sequence,
)


def test_extract_message_code_valid():
    assert extract_message_code("CSQX111I some text") == "CSQX111I"


def test_extract_message_code_with_plus():
    assert extract_message_code("+CSQX222E text") == "CSQX222E"


def test_extract_message_code_no_match():
    assert extract_message_code("unrelated text") == ""


def test_extract_queue_manager_valid():
    assert extract_queue_manager(" ?CSP7 some msg") == "CSP7"


def test_extract_queue_manager_no_match():
    assert extract_queue_manager("no manager here") is None


def _make_df(n=30, n_groups=2):
    rng = np.random.default_rng(0)
    groups = [f"QM{i}" for i in range(n_groups)]
    return pd.DataFrame({
        "qm": np.repeat(groups, n // n_groups),
        "code": rng.integers(0, 5, n).astype(float),
        "label": rng.integers(0, 2, n).astype(float),
    })


def test_create_sequence_shape():
    df = _make_df(30, 1)
    X, y = create_sequence(df, lookback=5, stride=1, id_col="qm",
                           y_col="label", x_cols=["code"], gap=-1)
    assert X.ndim == 3
    assert X.shape[1] == 5
    assert X.shape[2] == 1
    assert X.shape[0] == y.shape[0]


def test_create_sequence_empty_raises():
    df = _make_df(3, 1)
    with pytest.raises(ValueError):
        create_sequence(df, lookback=10, stride=1, id_col="qm",
                        y_col="label", x_cols=["code"], gap=-1)
