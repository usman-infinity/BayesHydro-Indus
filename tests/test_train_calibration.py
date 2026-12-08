from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.train import (
    HORIZON_DAYS,
    NODES,
    WINDOW_DAYS,
    _fit_temperature,
    _sliding_windows,
)


class TrainingSplitTests(unittest.TestCase):
    def test_target_horizons_do_not_cross_split_boundaries(self) -> None:
        day_count = 120
        dates = pd.date_range("2020-01-01", periods=day_count)
        rng = np.random.default_rng(42)
        values = rng.normal(size=(day_count, len(NODES), 6)).astype(np.float32)

        windows, _, masks, _ = _sliding_windows(dates, values)

        train_mask, validation_mask, test_mask = masks
        starts = np.arange(len(windows))
        target_start = starts + WINDOW_DAYS
        target_end = target_start + HORIZON_DAYS - 1
        train_boundary = int(day_count * 0.7)
        validation_boundary = int(day_count * 0.8)

        self.assertTrue(np.all(target_end[train_mask] < train_boundary))
        self.assertTrue(np.all(target_start[validation_mask] >= train_boundary))
        self.assertTrue(np.all(target_end[validation_mask] < validation_boundary))
        self.assertTrue(np.all(target_start[test_mask] >= validation_boundary))
        self.assertFalse(np.any(train_mask & validation_mask))
        self.assertFalse(np.any(validation_mask & test_mask))


class TemperatureScalingTests(unittest.TestCase):
    def test_temperature_is_positive_and_improves_validation_nll(self) -> None:
        logits = torch.tensor([-4.0, -2.0, 2.0, 4.0])
        labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

        temperature = _fit_temperature(logits, labels)
        before = F.binary_cross_entropy_with_logits(logits, labels)
        after = F.binary_cross_entropy_with_logits(logits / temperature, labels)

        self.assertGreater(temperature, 0)
        self.assertLess(float(after), float(before))


if __name__ == "__main__":
    unittest.main()
