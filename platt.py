"""Platt scaling and calibration metrics.

Platt scaling calibrates a binary classifier by fitting a one-dimensional
logistic regression that maps the model's raw scores (margins / logits) to
probabilities.  The logistic regression is fit on a held-out calibration
set — never on the training data — so it learns how the raw scores relate
to *empirical* outcome frequencies.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattScaler:
    """Map raw classifier scores to calibrated probabilities.

    sigma(a * score + b), with a and b learned on a calibration set.
    """

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e6, solver="lbfgs")

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "PlattScaler":
        self._lr.fit(np.asarray(scores).reshape(-1, 1), y)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]

    @property
    def coef(self) -> tuple[float, float]:
        return float(self._lr.coef_[0, 0]), float(self._lr.intercept_[0])


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray,
                               n_bins: int = 10) -> float:
    """Weighted average gap between confidence and accuracy per bin."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.any():
            gap = abs(probs[mask].mean() - y_true[mask].mean())
            ece += (mask.sum() / n) * gap
    return float(ece)


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    return float(np.mean((probs - y_true) ** 2))
