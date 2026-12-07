"""Probability calibration metrics and reliability diagrams."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _validated_inputs(
    y_true: np.ndarray, y_probability: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).reshape(-1)
    probability = np.asarray(y_probability, dtype=float).reshape(-1)
    if truth.size == 0 or truth.size != probability.size:
        raise ValueError("y_true and y_probability must be non-empty and equal length")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("y_probability must contain finite values in [0, 1]")
    return truth.astype(int), probability


def brier_score(y_true: np.ndarray, y_probability: np.ndarray) -> float:
    """Compute the mean squared error of probabilistic binary forecasts."""
    truth, probability = _validated_inputs(y_true, y_probability)
    return float(np.mean((probability - truth) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, y_probability: np.ndarray, n_bins: int = 10
) -> float:
    """Compute equal-width-bin expected calibration error."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    truth, probability = _validated_inputs(y_true, y_probability)
    bin_ids = np.minimum((probability * n_bins).astype(int), n_bins - 1)
    error = 0.0
    for bin_index in range(n_bins):
        in_bin = bin_ids == bin_index
        if in_bin.any():
            confidence = probability[in_bin].mean()
            frequency = truth[in_bin].mean()
            error += in_bin.mean() * abs(confidence - frequency)
    return float(error)


def roc_auc(y_true: np.ndarray, y_probability: np.ndarray) -> float:
    """Compute ROC-AUC; both positive and negative labels are required."""
    truth, probability = _validated_inputs(y_true, y_probability)
    return float(roc_auc_score(truth, probability))


def plot_reliability_diagram(
    y_true: np.ndarray, y_probability: np.ndarray, n_bins: int = 10
):
    """Plot observed event frequency against mean forecast probability."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    truth, probability = _validated_inputs(y_true, y_probability)

    bin_ids = np.minimum((probability * n_bins).astype(int), n_bins - 1)
    mean_probability = []
    event_frequency = []
    for bin_index in range(n_bins):
        in_bin = bin_ids == bin_index
        if in_bin.any():
            mean_probability.append(float(probability[in_bin].mean()))
            event_frequency.append(float(truth[in_bin].mean()))

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.plot(mean_probability, event_frequency, marker="o", label="Model")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
             ylabel="Observed event frequency", title="Reliability diagram")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    return figure, axis
