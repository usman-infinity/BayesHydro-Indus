# BayesHydro-Indus Experiment Results

- **Mode:** leave-one-year-out
- **Seeds:** 0
- **Bootstrap:** 10 resamples of 7-day blocks; 95% confidence intervals
- **Targets:** weather/soil-moisture proxy labels, not observed flood/salinity events

Values show the mean metric across seed/fold runs, followed by the hierarchical seed-and-block-bootstrap 95% interval.
ROC-AUC values exclude folds or resamples with only one target class.

| Method | Target | Brier (mean [95% CI]) | ECE (mean [95% CI]) | ROC-AUC (mean [95% CI]) |
| --- | --- | ---: | ---: | ---: |
| Constant forecast | flood_waterlogging | 0.1475 [0.1095, 0.1953] | 0.1059 [0.0797, 0.1498] | 0.5000 [0.5000, 0.5000] |
| Constant forecast | salinity | 0.0822 [0.0379, 0.1289] | 0.0638 [0.0192, 0.1097] | 0.5000 [0.5000, 0.5000] |
| Month climatology | flood_waterlogging | 0.1394 [0.1133, 0.1787] | 0.1276 [0.1155, 0.1853] | 0.6593 [0.5731, 0.7850] |
| Month climatology | salinity | 0.0782 [0.0276, 0.1319] | 0.0787 [0.0399, 0.1345] | 0.8038 [0.6963, 0.9022] |
| Logistic regression | flood_waterlogging | 0.1242 [0.1077, 0.1482] | 0.0857 [0.0762, 0.1352] | 0.7197 [0.6215, 0.8286] |
| Logistic regression | salinity | 0.0510 [0.0114, 0.0910] | 0.0510 [0.0202, 0.0980] | 0.9262 [0.8519, 0.9878] |
| GRU (no graph) | flood_waterlogging | 0.2428 [0.2387, 0.2464] | 0.3384 [0.2993, 0.3868] | 0.7102 [0.5749, 0.8152] |
| GRU (no graph) | salinity | 0.2626 [0.2596, 0.2673] | 0.4335 [0.3747, 0.4916] | 0.8612 [0.8214, 0.9747] |
| Bayesian STGCN (uncalibrated) | flood_waterlogging | 0.2532 [0.2521, 0.2541] | 0.3338 [0.2774, 0.3800] | 0.3618 [0.2811, 0.4609] |
| Bayesian STGCN (uncalibrated) | salinity | 0.2831 [0.2781, 0.2907] | 0.4556 [0.3968, 0.5080] | 0.8928 [0.8392, 0.9848] |
| Bayesian STGCN (temperature scaled) | flood_waterlogging | 0.2506 [0.2501, 0.2522] | 0.3316 [0.2760, 0.3771] | 0.3618 [0.2811, 0.4609] |
| Bayesian STGCN (temperature scaled) | salinity | 0.2515 [0.2513, 0.2519] | 0.4146 [0.3515, 0.4748] | 0.8928 [0.8392, 0.9848] |

## Monsoon folds

| Held-out year | Train windows | Validation windows | Test windows | Gap |
| ---: | ---: | ---: | ---: | ---: |
| 2020 | 1429 | 364 | 147 | 21 days |
| 2021 | 1418 | 362 | 147 | 21 days |
| 2022 | 1418 | 362 | 147 | 21 days |
| 2023 | 1418 | 362 | 147 | 21 days |
| 2024 | 1417 | 362 | 147 | 21 days |
| 2025 | 1423 | 363 | 147 | 21 days |
