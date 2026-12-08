import unittest

import numpy as np
import pandas as pd

from src.run_experiments import (
    _block_bootstrap_indices,
    _leave_one_year_out_folds,
)
from src.train import FEATURE_COLUMNS, NODES, WINDOW_DAYS, HORIZON_DAYS


class ExperimentTests(unittest.TestCase):
    def test_leave_one_year_out_holds_out_complete_monsoon_and_year(self):
        dates = pd.date_range("2018-01-01", "2022-12-31", freq="D")
        values = np.random.default_rng(1).normal(
            size=(len(dates), len(NODES), len(FEATURE_COLUMNS))
        ).astype(np.float32)
        sample_count = len(dates) - WINDOW_DAYS - HORIZON_DAYS + 1
        windows = np.empty(sample_count)

        folds = _leave_one_year_out_folds(dates, values, windows)

        self.assertEqual(
            {fold["held_out_year"] for fold in folds}, set(range(2018, 2023))
        )
        for fold in folds:
            train_dates = fold["target_dates"][fold["train_mask"]]
            validation_dates = fold["target_dates"][fold["validation_mask"]]
            test_dates = fold["target_dates"][fold["test_mask"]]
            test_end_dates = test_dates + pd.Timedelta(days=HORIZON_DAYS - 1)
            monsoon_start = pd.Timestamp(fold["monsoon_start"])
            monsoon_end_exclusive = pd.Timestamp(fold["monsoon_end"]) + pd.Timedelta(
                days=1
            )
            train_end_dates = train_dates + pd.Timedelta(days=HORIZON_DAYS - 1)

            self.assertFalse(np.any(train_dates.year == fold["held_out_year"]))
            self.assertFalse(np.any(validation_dates.year == fold["held_out_year"]))
            self.assertTrue(np.all(test_dates.year == fold["held_out_year"]))
            self.assertTrue(np.all(test_dates >= pd.Timestamp(fold["monsoon_start"])))
            self.assertTrue(np.all(test_end_dates <= pd.Timestamp(fold["monsoon_end"])))
            self.assertLess(
                train_end_dates.max(),
                validation_dates.min() - pd.Timedelta(days=21),
            )
            self.assertTrue(
                np.all(
                    (train_end_dates < monsoon_start - pd.Timedelta(days=21))
                    | (
                        train_dates
                        >= monsoon_end_exclusive + pd.Timedelta(days=21)
                    )
                )
            )

    def test_block_bootstrap_is_reproducible_and_never_crosses_date_gaps(self):
        dates = pd.DatetimeIndex(
            [
                *pd.date_range("2024-01-01", periods=3, freq="D"),
                *pd.date_range("2024-02-01", periods=3, freq="D"),
            ]
        )
        targets = np.tile(np.array([0, 1], dtype=np.float32), (6, len(NODES), 1))

        first = _block_bootstrap_indices(
            dates, targets, block_days=2, resamples=8, rng=np.random.default_rng(5)
        )
        second = _block_bootstrap_indices(
            dates, targets, block_days=2, resamples=8, rng=np.random.default_rng(5)
        )

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (8, len(dates)))
        for replicate in first:
            for block in replicate.reshape(-1, 2):
                self.assertEqual((dates[block[1]] - dates[block[0]]).days, 1)
