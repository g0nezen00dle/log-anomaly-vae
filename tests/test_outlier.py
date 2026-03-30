"""Unit tests for OutlierDetector."""
import numpy as np
import pytest

from log_anomaly_vae.outlier import OutlierDetector


RNG = np.random.default_rng(42)
Z = RNG.standard_normal((200, 8))


@pytest.mark.parametrize("algo", ["iforest", "lof", "ocsvm"])
def test_predict_labels(algo):
    det = OutlierDetector(algo)
    det.fit(Z)
    labels = det.predict(Z)
    assert set(labels).issubset({"inlier", "outlier"})
    assert labels.shape == (200,)


@pytest.mark.parametrize("algo", ["iforest", "lof", "ocsvm"])
def test_predict_binary(algo):
    det = OutlierDetector(algo)
    det.fit(Z)
    labels = det.predict_binary(Z)
    assert set(labels).issubset({0, 1})


def test_invalid_algorithm():
    with pytest.raises(ValueError):
        OutlierDetector("kmeans")


def test_compare_returns_float():
    d1 = OutlierDetector("iforest")
    d2 = OutlierDetector("lof")
    d1.fit(Z)
    d2.fit(Z)
    kappa = d1.compare(d2, Z)
    assert isinstance(kappa, float)
