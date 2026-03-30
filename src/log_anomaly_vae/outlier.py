"""
outlier.py
----------
Outlier detection on VAE latent representations using scikit-learn estimators.

Supported algorithms
~~~~~~~~~~~~~~~~~~~~
- ``"iforest"``  : Isolation Forest
- ``"lof"``      : Local Outlier Factor
- ``"ocsvm"``    : One-Class SVM
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

Algorithm = Literal["iforest", "lof", "ocsvm"]

_ALGO_DEFAULTS: dict[str, dict] = {
    "iforest": {"random_state": 1234, "contamination": 0.01},
    "lof": {"n_neighbors": 20, "contamination": 0.01},
    "ocsvm": {"nu": 0.005, "kernel": "rbf"},
}


class OutlierDetector:
    """Fit and predict outliers in a latent embedding space.

    Each algorithm is wrapped in a ``StandardScaler → estimator`` pipeline so
    features are always normalised before scoring.

    Parameters
    ----------
    algorithm:
        One of ``"iforest"``, ``"lof"``, or ``"ocsvm"``.
    **estimator_kwargs:
        Override the default hyperparameters of the underlying estimator.

    Examples
    --------
    >>> detector = OutlierDetector("iforest", contamination=0.02)
    >>> detector.fit(Z_train)
    >>> labels = detector.predict(Z_test)   # "inlier" / "outlier"
    >>> scores = detector.score_samples(Z_test)
    """

    def __init__(self, algorithm: Algorithm = "iforest", **estimator_kwargs):
        if algorithm not in _ALGO_DEFAULTS:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose from {list(_ALGO_DEFAULTS)}."
            )
        self.algorithm = algorithm
        params = {**_ALGO_DEFAULTS[algorithm], **estimator_kwargs}
        estimator = self._build_estimator(algorithm, params)
        self.pipeline = Pipeline([("scale", StandardScaler()), (algorithm, estimator)])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_estimator(algorithm: Algorithm, params: dict):
        if algorithm == "iforest":
            return IsolationForest(**params)
        if algorithm == "lof":
            return LocalOutlierFactor(**params)
        if algorithm == "ocsvm":
            return OneClassSVM(**params)
        raise ValueError(algorithm)

    @property
    def _estimator(self):
        return self.pipeline.named_steps[self.algorithm]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, Z: np.ndarray) -> "OutlierDetector":
        """Fit the detector on latent vectors *Z* (shape ``(n, z_dim)``)."""
        self.pipeline.fit(Z)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Return string labels ``"inlier"`` / ``"outlier"`` for each row of *Z*.

        For LOF the decision threshold is ``estimator.offset_``.
        For IForest and OneClassSVM the estimator's ``predict`` returns
        ``+1`` (inlier) or ``-1`` (outlier).
        """
        if self.algorithm == "lof":
            scores = self._estimator.negative_outlier_factor_
            threshold = self._estimator.offset_
            raw = np.where(scores < threshold, -1, 1)
        else:
            raw = self.pipeline.predict(Z)
        return np.where(raw == -1, "outlier", "inlier")

    def score_samples(self, Z: np.ndarray) -> np.ndarray:
        """Return a continuous anomaly score for each row.

        Higher scores indicate *more normal* points (consistent with
        scikit-learn's convention for Isolation Forest and OneClassSVM).
        For LOF the ``negative_outlier_factor_`` values are returned directly.
        """
        if self.algorithm == "lof":
            return self._estimator.negative_outlier_factor_
        return self.pipeline.score_samples(Z)

    def predict_binary(self, Z: np.ndarray) -> np.ndarray:
        """Return integer labels: ``1`` = outlier, ``0`` = inlier."""
        return (self.predict(Z) == "outlier").astype(int)

    def summary(self, Z: np.ndarray, label_col: Optional[pd.Series] = None) -> pd.DataFrame:
        """Return a summary DataFrame of predictions.

        Parameters
        ----------
        Z:
            Latent vectors.
        label_col:
            Optional ground-truth binary incident labels aligned with *Z*.

        Returns
        -------
        pd.DataFrame with columns ``["prediction", "score"]`` and optionally
        ``["ground_truth"]``.
        """
        preds = self.predict(Z)
        scores = self.score_samples(Z)
        df = pd.DataFrame({"prediction": preds, "score": scores})
        if label_col is not None:
            df["ground_truth"] = label_col
        return df

    def compare(self, other: "OutlierDetector", Z: np.ndarray) -> float:
        """Compute the Cohen's κ agreement between this and another detector."""
        from sklearn.metrics import cohen_kappa_score  # local import; optional dep

        return cohen_kappa_score(self.predict(Z), other.predict(Z))
