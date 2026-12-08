"""Forecast helpers for hydro-risk baseline comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _validate_windows_and_targets(
    windows: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    windows = np.asarray(windows, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if windows.ndim != 4:
        raise ValueError("windows must have shape (samples, days, nodes, features)")
    if targets.shape != (windows.shape[0], windows.shape[2], 2):
        raise ValueError("targets must have shape (samples, nodes, 2)")
    if windows.shape[0] == 0:
        raise ValueError("at least one window is required")
    if not np.isfinite(windows).all() or not np.isfinite(targets).all():
        raise ValueError("windows and targets must contain only finite values")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must be binary")
    return windows, targets


def constant_forecast(
    train_targets: np.ndarray, test_targets: np.ndarray
) -> np.ndarray:
    """Forecast each target using its training-set positive rate."""
    train_targets = np.asarray(train_targets, dtype=np.float32)
    test_targets = np.asarray(test_targets)
    if train_targets.ndim != 3 or train_targets.shape[2] != 2:
        raise ValueError("train_targets must have shape (samples, nodes, 2)")
    if test_targets.ndim != 3 or test_targets.shape[1:] != train_targets.shape[1:]:
        raise ValueError("test_targets must match the training node and target dimensions")
    rates = train_targets.mean(axis=(0, 1))
    return np.broadcast_to(rates, test_targets.shape).copy()


def month_climatology_forecast(
    train_targets: np.ndarray,
    test_targets: np.ndarray,
    train_months: np.ndarray,
    test_months: np.ndarray,
) -> np.ndarray:
    """Forecast per-node and per-calendar-month training positive rates.

    A node's overall training positive rate is used only if a month is absent
    from training for that node.
    """
    train_targets = np.asarray(train_targets, dtype=np.float32)
    test_targets = np.asarray(test_targets)
    train_months = np.asarray(train_months, dtype=int)
    test_months = np.asarray(test_months, dtype=int)
    if train_targets.ndim != 3 or train_targets.shape[2] != 2:
        raise ValueError("train_targets must have shape (samples, nodes, 2)")
    if test_targets.ndim != 3 or test_targets.shape[1:] != train_targets.shape[1:]:
        raise ValueError("test_targets must match the training node and target dimensions")
    if train_months.shape != (train_targets.shape[0],):
        raise ValueError("train_months must have one month for every training sample")
    if test_months.shape != (test_targets.shape[0],):
        raise ValueError("test_months must have one month for every test sample")
    if not np.isin(train_months, np.arange(1, 13)).all() or not np.isin(
        test_months, np.arange(1, 13)
    ).all():
        raise ValueError("calendar months must be integers in [1, 12]")

    node_rates = train_targets.mean(axis=0)
    predictions = np.empty_like(test_targets, dtype=np.float32)
    for node_index in range(train_targets.shape[1]):
        for month in np.unique(test_months):
            test_mask = test_months == month
            train_mask = train_months == month
            if train_mask.any():
                rate = train_targets[train_mask, node_index].mean(axis=0)
            else:
                rate = node_rates[node_index]
            predictions[test_mask, node_index] = rate
    return predictions


def logistic_regression_forecast(
    windows: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    target_dates: pd.DatetimeIndex,
    max_iter: int = 1000,
    random_state: int | None = None,
) -> np.ndarray:
    """Fit shared per-target logistic regression on standardized node samples.

    Features comprise the last observed day, the 14-day mean, and the sine and
    cosine of target day-of-year. One shared classifier per target is trained
    from all nodes and all training windows.
    """
    windows, targets = _validate_windows_and_targets(windows, targets)
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    if train_mask.shape != (windows.shape[0],) or test_mask.shape != train_mask.shape:
        raise ValueError("train_mask and test_mask must have one entry per window")
    if np.any(train_mask & test_mask) or not train_mask.any() or not test_mask.any():
        raise ValueError("train/test masks must be non-empty and disjoint")
    target_dates = pd.DatetimeIndex(target_dates)
    if len(target_dates) != windows.shape[0]:
        raise ValueError("target_dates must have one date per window")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    last_day = windows[:, -1]
    window_mean = windows.mean(axis=1)
    day_of_year = target_dates.dayofyear.to_numpy(dtype=np.float64)
    angle = 2 * np.pi * (day_of_year - 1) / 365.25
    seasonal = np.stack((np.sin(angle), np.cos(angle)), axis=-1).astype(np.float32)
    seasonal = np.broadcast_to(
        seasonal[:, None, :], (windows.shape[0], windows.shape[2], 2)
    )
    features = np.concatenate((last_day, window_mean, seasonal), axis=-1)
    sample_count, node_count, feature_count = features.shape
    flattened_features = features.reshape(sample_count * node_count, feature_count)
    flattened_targets = targets.reshape(sample_count * node_count, 2)
    flat_train = np.repeat(train_mask, node_count)
    flat_test = np.repeat(test_mask, node_count)
    predictions = np.empty((int(flat_test.sum()), 2), dtype=np.float32)

    for target_index in range(2):
        scaler = StandardScaler()
        train_features = scaler.fit_transform(flattened_features[flat_train])
        test_features = scaler.transform(flattened_features[flat_test])
        train_labels = flattened_targets[flat_train, target_index].astype(int)
        if np.unique(train_labels).size != 2:
            raise ValueError(
                f"Logistic regression target {target_index} must have both classes in training"
            )
        estimator = LogisticRegression(
            max_iter=max_iter, solver="lbfgs", random_state=random_state
        )
        estimator.fit(train_features, train_labels)
        predictions[:, target_index] = estimator.predict_proba(test_features)[:, 1]

    return predictions.reshape(int(test_mask.sum()), node_count, 2)


def evaluate_probability_forecasts(
    targets: np.ndarray, probabilities: np.ndarray, target_names: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    """Compute calibration and discrimination metrics separately per target."""
    from src.evaluation.calibration import (
        brier_score,
        expected_calibration_error,
        roc_auc,
    )

    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.shape != probabilities.shape or targets.ndim != 3:
        raise ValueError("targets and probabilities must have matching (samples, nodes, 2) shapes")
    if targets.shape[2] != len(target_names):
        raise ValueError("target_names must match the final target dimension")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("probabilities must be finite values in [0, 1]")

    metrics = {}
    for index, name in enumerate(target_names):
        truth = targets[:, :, index].reshape(-1).astype(int)
        probability = probabilities[:, :, index].reshape(-1)
        if np.unique(truth).size != 2:
            raise ValueError(f"{name} must contain both classes to compute ROC-AUC")
        metrics[name] = {
            "brier_score": brier_score(truth, probability),
            "expected_calibration_error": expected_calibration_error(
                truth, probability, n_bins=10
            ),
            "roc_auc": roc_auc(truth, probability),
        }
    return metrics
