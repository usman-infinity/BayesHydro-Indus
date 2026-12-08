import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.calibration import (
    brier_score,
    expected_calibration_error,
    roc_auc,
)
from src.models.bayesian_stgcn import DirectedGraphConv
from src.train import HORIZON_DAYS, NODES, WINDOW_DAYS, _sliding_windows


def _sample_features(day_count: int = 120) -> tuple[pd.DatetimeIndex, np.ndarray]:
    dates = pd.date_range("2020-01-01", periods=day_count)
    values = np.random.default_rng(42).normal(
        size=(day_count, len(NODES), 6)
    ).astype(np.float32)
    return dates, values


def test_chronological_split_has_no_train_test_overlap() -> None:
    dates, values = _sample_features()
    windows, _, masks, _ = _sliding_windows(dates, values)
    train_mask, _, test_mask = masks
    starts = np.arange(len(windows))
    target_start = starts + WINDOW_DAYS
    target_end = target_start + HORIZON_DAYS - 1

    assert not np.any(train_mask & test_mask)
    assert np.intersect1d(
        np.flatnonzero(train_mask), np.flatnonzero(test_mask)
    ).size == 0
    assert target_end[train_mask].max() < target_start[test_mask].min()


def test_label_thresholds_use_training_targets_only() -> None:
    dates, values = _sample_features()
    _, original_labels, masks, original_thresholds = _sliding_windows(dates, values)
    train_mask = masks[0]

    changed = values.copy()
    train_boundary = int(len(dates) * 0.7)
    changed[train_boundary:] += 10_000
    _, changed_labels, changed_masks, changed_thresholds = _sliding_windows(
        dates, changed
    )

    assert original_thresholds == changed_thresholds
    np.testing.assert_array_equal(
        original_labels[train_mask], changed_labels[train_mask]
    )
    np.testing.assert_array_equal(train_mask, changed_masks[0])


def test_calibration_metrics_match_known_binary_cases() -> None:
    labels = np.array([0, 1])
    perfect = np.array([0.0, 1.0])
    moderate = np.array([0.25, 0.75])

    assert brier_score(labels, perfect) == pytest.approx(0.0)
    assert expected_calibration_error(labels, perfect) == pytest.approx(0.0)
    assert roc_auc(labels, perfect) == pytest.approx(1.0)
    assert brier_score(labels, moderate) == pytest.approx(0.0625)
    assert expected_calibration_error(labels, moderate) == pytest.approx(0.25)
    assert roc_auc(labels, moderate) == pytest.approx(1.0)
    assert roc_auc(labels, moderate[::-1]) == pytest.approx(0.0)


def test_directed_graph_convolution_normalizes_rows_and_preserves_shape() -> None:
    convolution = DirectedGraphConv(in_features=1, out_features=1)
    with torch.no_grad():
        convolution.linear.weight.fill_(1.0)
        convolution.linear.bias.zero_()
    adjacency = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    features = torch.tensor([[[2.0], [6.0]]])

    output = convolution(features, adjacency)

    assert output.shape == (1, 2, 1)
    torch.testing.assert_close(output, torch.tensor([[[2.0], [4.0]]]))

    batched = convolution(torch.ones((3, 5, 2, 1)), adjacency)
    assert batched.shape == (3, 5, 2, 1)


def test_directed_graph_convolution_rejects_invalid_shapes() -> None:
    convolution = DirectedGraphConv(in_features=1, out_features=2)

    with pytest.raises(ValueError, match="node and feature"):
        convolution(torch.ones(1), torch.eye(1))
    with pytest.raises(ValueError, match="matching x's nodes"):
        convolution(torch.ones((2, 3, 1)), torch.eye(4))
