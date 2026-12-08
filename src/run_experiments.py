"""Seeded hydro-risk experiments with temporal block-bootstrap intervals."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.baselines import (
    constant_forecast,
    logistic_regression_forecast,
    month_climatology_forecast,
)
from src.evaluation.calibration import (
    brier_score,
    expected_calibration_error,
    roc_auc,
)
from src.models.bayesian_stgcn import BayesianHydroSTGCN
from src.train import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    MODEL_DIR,
    NODES,
    TARGET_NAMES,
    WINDOW_DAYS,
    _adjacency,
    _fit_temperature,
    _sliding_windows,
    load_daily_grid,
)

EXPERIMENTS_PATH = MODEL_DIR / "experiments.json"
RESULTS_PATH = ROOT / "results.md"
BLOCK_DAYS = 7
DEFAULT_BOOTSTRAP_RESAMPLES = 1000
CONFIDENCE_LEVEL = 0.95
PATIENCE = 5
MODEL_CONFIG = {
    "input_features": len(FEATURE_COLUMNS),
    "graph_features": 16,
    "hidden_size": 32,
    "output_features": len(TARGET_NAMES),
    "dropout": 0.25,
}
METHODS = (
    "Constant forecast",
    "Month climatology",
    "Logistic regression",
    "GRU (no graph)",
    "Bayesian STGCN (uncalibrated)",
    "Bayesian STGCN (temperature scaled)",
)
METRIC_NAMES = ("brier_score", "ece", "roc_auc")


class HydroGRUBaseline(nn.Module):
    """Node-shared GRU baseline with no graph convolution."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(
            MODEL_CONFIG["input_features"],
            MODEL_CONFIG["hidden_size"],
            batch_first=True,
        )
        self.dropout = nn.Dropout(MODEL_CONFIG["dropout"])
        self.output = nn.Linear(
            MODEL_CONFIG["hidden_size"], MODEL_CONFIG["output_features"]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time_steps, nodes, features = x.shape
        per_node = x.permute(0, 2, 1, 3).reshape(
            batch * nodes, time_steps, features
        )
        sequence, _ = self.gru(per_node)
        return self.output(self.dropout(sequence[:, -1])).reshape(
            batch, nodes, -1
        )


def _make_targets_for_training_mask(
    values: np.ndarray, train_mask: np.ndarray
) -> tuple[np.ndarray, dict[str, dict[str, list[float]]]]:
    """Build the trainer's proxy labels using only this fold's training dates."""
    sample_count = len(values) - WINDOW_DAYS - HORIZON_DAYS + 1
    future = np.stack(
        [
            values[start + WINDOW_DAYS : start + WINDOW_DAYS + HORIZON_DAYS]
            for start in range(sample_count)
        ],
        axis=0,
    )
    rain = future[:, :, :, FEATURE_COLUMNS.index("precipitation_sum")].sum(axis=1)
    et0 = future[
        :, :, :, FEATURE_COLUMNS.index("et0_fao_evapotranspiration")
    ].mean(axis=1)
    shallow = future[
        :, :, :, FEATURE_COLUMNS.index("soil_moisture_0_to_7cm")
    ].mean(axis=1)
    deep = future[
        :, :, :, FEATURE_COLUMNS.index("soil_moisture_7_to_28cm")
    ].mean(axis=1)

    thresholds: dict[str, dict[str, list[float]]] = {
        "flood_waterlogging": {
            "future_7d_precipitation_q90_mm": [],
            "future_7d_shallow_moisture_q75": [],
        },
        "salinity": {
            "future_7d_deep_moisture_q25": [],
            "future_7d_et0_q75_mm": [],
        },
    }
    labels = np.zeros((sample_count, len(NODES), len(TARGET_NAMES)), dtype=np.float32)
    for node in range(len(NODES)):
        rain_q90 = float(np.quantile(rain[train_mask, node], 0.90))
        shallow_q75 = float(np.quantile(shallow[train_mask, node], 0.75))
        deep_q25 = float(np.quantile(deep[train_mask, node], 0.25))
        et0_q75 = float(np.quantile(et0[train_mask, node], 0.75))
        thresholds["flood_waterlogging"]["future_7d_precipitation_q90_mm"].append(
            rain_q90
        )
        thresholds["flood_waterlogging"]["future_7d_shallow_moisture_q75"].append(
            shallow_q75
        )
        thresholds["salinity"]["future_7d_deep_moisture_q25"].append(deep_q25)
        thresholds["salinity"]["future_7d_et0_q75_mm"].append(et0_q75)
        labels[:, node, 0] = (rain[:, node] >= rain_q90) & (
            shallow[:, node] >= shallow_q75
        )
        labels[:, node, 1] = (deep[:, node] <= deep_q25) & (
            et0[:, node] >= et0_q75
        )
    return labels, thresholds


def _standard_fold(
    dates: pd.DatetimeIndex, values: np.ndarray
) -> tuple[dict, np.ndarray]:
    windows, targets, masks, thresholds = _sliding_windows(dates, values)
    train_mask, validation_mask, test_mask = masks
    starts = np.arange(len(windows))
    target_dates = pd.DatetimeIndex(dates[starts + WINDOW_DAYS])
    return (
        {
            "name": "chronological_70_10_20",
            "windows": windows,
            "targets": targets,
            "train_mask": train_mask,
            "validation_mask": validation_mask,
            "test_mask": test_mask,
            "target_dates": target_dates,
            "thresholds": thresholds,
        },
        windows,
    )


def _leave_one_year_out_folds(
    dates: pd.DatetimeIndex, values: np.ndarray, windows: np.ndarray
) -> list[dict]:
    sample_count = len(windows)
    starts = np.arange(sample_count)
    target_start_indices = starts + WINDOW_DAYS
    target_end_indices = target_start_indices + HORIZON_DAYS - 1
    target_dates = pd.DatetimeIndex(dates[target_start_indices])
    target_end_dates = pd.DatetimeIndex(dates[target_end_indices])
    folds = []

    for year in sorted(set(dates.year)):
        monsoon_start = pd.Timestamp(year=year, month=6, day=1)
        monsoon_end_exclusive = pd.Timestamp(year=year, month=11, day=1)
        gap = pd.Timedelta(days=21)
        test_mask = (
            (target_dates.year == year)
            & (target_dates >= monsoon_start)
            & (target_end_dates < monsoon_end_exclusive)
        )
        if not test_mask.any():
            continue

        eligible = target_dates.year != year
        eligible &= (
            (target_end_dates < monsoon_start - gap)
            | (target_dates >= monsoon_end_exclusive + gap)
        )
        eligible_indices = np.flatnonzero(eligible)
        if eligible_indices.size < 100:
            raise ValueError(f"Too few remaining-year windows for leave-out year {year}")

        validation_position = int(eligible_indices.size * 0.8)
        validation_boundary = target_dates[eligible_indices[validation_position]]
        train_mask = eligible & (target_end_dates < validation_boundary - gap)
        validation_mask = eligible & (target_dates >= validation_boundary)
        if not train_mask.any() or not validation_mask.any():
            raise ValueError(
                f"Leave-out year {year} produced an empty train/validation split"
            )

        targets, thresholds = _make_targets_for_training_mask(values, train_mask)
        folds.append(
            {
                "name": f"monsoon_{year}",
                "held_out_year": int(year),
                "monsoon_start": monsoon_start.date().isoformat(),
                "monsoon_end": (monsoon_end_exclusive - pd.Timedelta(days=1))
                .date()
                .isoformat(),
                "gap_days": 21,
                "windows": windows,
                "targets": targets,
                "train_mask": train_mask,
                "validation_mask": validation_mask,
                "test_mask": test_mask,
                "target_dates": target_dates,
                "thresholds": thresholds,
            }
        )
    if not folds:
        raise ValueError("No complete Jun-Oct calendar-year monsoon periods found")
    return folds


def _standardize(
    train_windows: np.ndarray, other_windows: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    mean = train_windows.mean(axis=(0, 1, 2))
    scale = train_windows.std(axis=(0, 1, 2))
    scale[scale < 1e-6] = 1.0
    normalized_train = (train_windows - mean) / scale
    normalized_others = [(part - mean) / scale for part in other_windows]
    return normalized_train, normalized_others, mean, scale


def _train_gru(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    test_x: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.from_numpy(train_x.astype(np.float32)),
        torch.from_numpy(train_y.astype(np.float32)),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    model = HydroGRUBaseline()
    positives = train_y.sum(axis=(0, 1))
    total = train_y.shape[0] * train_y.shape[1]
    pos_weight = torch.tensor(
        (total - positives) / np.maximum(positives, 1.0), dtype=torch.float32
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x_validation = torch.from_numpy(validation_x.astype(np.float32))
    y_validation = torch.from_numpy(validation_y.astype(np.float32))
    best_loss, best_state, stale = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(x_validation), y_validation).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("GRU experiment did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(
            model(torch.from_numpy(test_x.astype(np.float32)))
        ).numpy()


def _train_stgcn(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    test_x: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.from_numpy(train_x.astype(np.float32)),
        torch.from_numpy(train_y.astype(np.float32)),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    model = BayesianHydroSTGCN(**MODEL_CONFIG)
    adjacency = torch.from_numpy(_adjacency())
    positives = train_y.sum(axis=(0, 1))
    total = train_y.shape[0] * train_y.shape[1]
    pos_weight = torch.tensor(
        (total - positives) / np.maximum(positives, 1.0), dtype=torch.float32
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x_validation = torch.from_numpy(validation_x.astype(np.float32))
    y_validation = torch.from_numpy(validation_y.astype(np.float32))
    best_loss, best_state, stale = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x, adjacency), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(
                model(x_validation, adjacency), y_validation
            ).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("STGCN experiment did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    x_validation = torch.from_numpy(validation_x.astype(np.float32))
    x_test_tensor = torch.from_numpy(test_x.astype(np.float32))
    validation_logits, _ = model.predict_with_uncertainty(
        x_validation, adjacency, num_samples=50
    )
    test_logits, _ = model.predict_with_uncertainty(
        x_test_tensor, adjacency, num_samples=50
    )
    temperatures = [
        _fit_temperature(
            validation_logits[:, :, index].reshape(-1),
            y_validation[:, :, index].reshape(-1),
        )
        for index in range(len(TARGET_NAMES))
    ]
    temperature_tensor = torch.tensor(temperatures, dtype=test_logits.dtype)
    uncalibrated = torch.sigmoid(test_logits).numpy()
    calibrated = torch.sigmoid(test_logits / temperature_tensor).numpy()
    return uncalibrated, calibrated


def _block_bootstrap_indices(
    dates: pd.DatetimeIndex,
    targets: np.ndarray,
    block_days: int,
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create moving-block indices, keeping all nodes from each date together."""
    targets = np.asarray(targets)
    if targets.ndim != 3 or len(dates) != len(targets):
        raise ValueError(
            "targets must have shape (samples, nodes, targets) matching dates"
        )
    if block_days <= 0 or resamples <= 0:
        raise ValueError("block_days and resamples must be positive")

    boundaries = np.flatnonzero(np.diff(dates.values).astype("timedelta64[D]").astype(int) != 1) + 1
    segments = np.split(np.arange(len(dates)), boundaries)
    blocks = []
    for segment in segments:
        if len(segment) >= block_days:
            blocks.extend(
                segment[start : start + block_days]
                for start in range(len(segment) - block_days + 1)
            )
        elif len(segment):
            blocks.append(segment)
    if not blocks:
        raise ValueError("No date blocks available for block bootstrap")

    result = np.empty((resamples, len(dates)), dtype=np.int64)
    for replicate in range(resamples):
        pieces = []
        total = 0
        while total < len(dates):
            block = blocks[int(rng.integers(0, len(blocks)))]
            pieces.append(block)
            total += len(block)
        result[replicate] = np.concatenate(pieces)[: len(dates)]
    return result


def _metrics_for_sample(
    targets: np.ndarray, probabilities: np.ndarray
) -> np.ndarray:
    values = np.empty((len(TARGET_NAMES), len(METRIC_NAMES)), dtype=np.float64)
    for target_index in range(len(TARGET_NAMES)):
        truth = targets[:, :, target_index].reshape(-1)
        probability = probabilities[:, :, target_index].reshape(-1)
        values[target_index] = (
            brier_score(truth, probability),
            expected_calibration_error(truth, probability, n_bins=10),
            roc_auc(truth, probability)
            if np.unique(truth).size == 2
            else np.nan,
        )
    return values


def _summarize(
    records: dict[str, list[dict]],
    fold_names: list[str],
    seed_count: int,
    resamples: int,
    rng: np.random.Generator,
) -> tuple[list[dict], dict]:
    result_rows = []
    point_estimates: dict[str, dict[str, dict[str, list]]] = {}
    bootstrap_values: dict[str, dict[str, dict[tuple[str, int], np.ndarray]]] = {}

    for method, method_records in records.items():
        point_estimates[method] = {}
        bootstrap_values[method] = {}
        for target_index, target_name in enumerate(TARGET_NAMES):
            point_estimates[method][target_name] = {
                metric: [] for metric in METRIC_NAMES
            }
            bootstrap_values[method][target_name] = {}
        for record in method_records:
            point = _metrics_for_sample(record["targets"], record["probabilities"])
            boot = np.empty(
                (resamples, len(TARGET_NAMES), len(METRIC_NAMES)),
                dtype=np.float64,
            )
            for replicate, indices in enumerate(record["bootstrap_indices"]):
                boot[replicate] = _metrics_for_sample(
                    record["targets"][indices],
                    record["probabilities"][indices],
                )
            for target_index, target_name in enumerate(TARGET_NAMES):
                for metric_index, metric_name in enumerate(METRIC_NAMES):
                    point_estimates[method][target_name][metric_name].append(
                        float(point[target_index, metric_index])
                    )
                bootstrap_values[method][target_name][
                    (record["fold"], record["seed"])
                ] = boot[:, target_index, :]

    hierarchical_fold_indices = rng.integers(
        0, len(fold_names), size=(resamples, len(fold_names))
    )
    hierarchical_seed_indices = rng.integers(
        0, seed_count, size=(resamples, len(fold_names), seed_count)
    )
    hierarchical_bootstrap_indices = rng.integers(
        0, resamples, size=(resamples, len(fold_names), seed_count)
    )

    for method in records:
        for target_index, target_name in enumerate(TARGET_NAMES):
            metric_summary = {}
            for metric_index, metric_name in enumerate(METRIC_NAMES):
                point_values = np.asarray(
                    point_estimates[method][target_name][metric_name],
                    dtype=np.float64,
                )
                bootstrap_means = np.empty(resamples, dtype=np.float64)
                for replicate in range(resamples):
                    sampled_values = []
                    for fold_draw_index in hierarchical_fold_indices[replicate]:
                        fold = fold_names[int(fold_draw_index)]
                        for seed_draw_index in range(seed_count):
                            seed = int(
                                hierarchical_seed_indices[
                                    replicate, fold_draw_index, seed_draw_index
                                ]
                            )
                            boot_index = int(
                                hierarchical_bootstrap_indices[
                                    replicate, fold_draw_index, seed_draw_index
                                ]
                            )
                            boot = bootstrap_values[method][target_name].get(
                                (fold, seed)
                            )
                            if boot is not None:
                                sampled_values.append(boot[boot_index, metric_index])
                    finite_values = np.asarray(sampled_values, dtype=np.float64)
                    finite_values = finite_values[np.isfinite(finite_values)]
                    bootstrap_means[replicate] = (
                        float(finite_values.mean())
                        if finite_values.size
                        else np.nan
                    )
                finite_points = point_values[np.isfinite(point_values)]
                finite_bootstrap_means = bootstrap_means[
                    np.isfinite(bootstrap_means)
                ]
                metric_summary[metric_name] = {
                    "mean": (
                        float(finite_points.mean()) if finite_points.size else None
                    ),
                    "ci95": (
                        [
                            float(np.quantile(finite_bootstrap_means, 0.025)),
                            float(np.quantile(finite_bootstrap_means, 0.975)),
                        ]
                        if finite_bootstrap_means.size
                        else [None, None]
                    ),
                }
            result_rows.append(
                {
                    "method": method,
                    "target": target_name,
                    **metric_summary,
                }
            )
    return result_rows, {
        "hierarchical_seed_and_block_bootstrap_resamples": resamples,
        "confidence_level": CONFIDENCE_LEVEL,
    }


def _format_ci(metric: dict[str, float]) -> str:
    if metric["mean"] is None:
        return "N/A"
    if metric["ci95"][0] is None or metric["ci95"][1] is None:
        return f"{metric['mean']:.4f} [N/A]"
    return f"{metric['mean']:.4f} [{metric['ci95'][0]:.4f}, {metric['ci95'][1]:.4f}]"


def _write_outputs(output: dict) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# BayesHydro-Indus Experiment Results",
        "",
        f"- **Mode:** {output['experiment']['mode']}",
        f"- **Seeds:** {', '.join(map(str, output['experiment']['seeds']))}",
        f"- **Bootstrap:** {output['experiment']['bootstrap_resamples']} resamples "
        f"of {output['experiment']['block_days']}-day blocks; 95% confidence intervals",
        "- **Targets:** weather/soil-moisture proxy labels, not observed flood/salinity events",
        "",
        "Values show the mean metric across seed/fold runs, followed by the hierarchical "
        "seed-and-block-bootstrap 95% interval.",
        "ROC-AUC values exclude folds or resamples with only one target class.",
        "",
        "| Method | Target | Brier (mean [95% CI]) | ECE (mean [95% CI]) | ROC-AUC (mean [95% CI]) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in output["results"]:
        lines.append(
            f"| {row['method']} | {row['target']} | "
            f"{_format_ci(row['brier_score'])} | "
            f"{_format_ci(row['ece'])} | "
            f"{_format_ci(row['roc_auc'])} |"
        )
    if output["experiment"]["mode"] == "leave-one-year-out":
        lines.extend(
            [
                "",
                "## Monsoon folds",
                "",
                "| Held-out year | Train windows | Validation windows | Test windows | Gap |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for fold in output["folds"]:
            lines.append(
                f"| {fold['held_out_year']} | {fold['train_samples']} | "
                f"{fold['validation_samples']} | {fold['test_samples']} | "
                f"{fold['gap_days']} days |"
            )
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved JSON: {EXPERIMENTS_PATH}")
    print(f"Saved Markdown: {RESULTS_PATH}")


def run_experiments(
    seeds: int = 10,
    mode: str = "standard",
    epochs: int = 20,
    batch_size: int = 64,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    block_days: int = BLOCK_DAYS,
) -> dict:
    """Run seeded train/baseline comparisons and summarize block-bootstrap CIs."""
    if seeds <= 0 or epochs <= 0 or batch_size <= 0:
        raise ValueError("seeds, epochs, and batch_size must be positive")
    if bootstrap_resamples <= 0 or block_days <= 0:
        raise ValueError("bootstrap_resamples and block_days must be positive")
    if mode not in ("standard", "leave-one-year-out"):
        raise ValueError("mode must be 'standard' or 'leave-one-year-out'")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    dates, values = load_daily_grid()
    windows, _, _, _ = _sliding_windows(dates, values)
    if mode == "standard":
        standard_fold, _ = _standard_fold(dates, values)
        folds = [standard_fold]
    else:
        folds = _leave_one_year_out_folds(dates, values, windows)

    records: dict[str, list[dict]] = {method: [] for method in METHODS}
    fold_metadata = []
    for fold_number, fold in enumerate(folds):
        train_mask = fold["train_mask"]
        validation_mask = fold["validation_mask"]
        test_mask = fold["test_mask"]
        targets = fold["targets"]
        train_windows = windows[train_mask]
        validation_windows = windows[validation_mask]
        test_windows = windows[test_mask]
        train_targets = targets[train_mask]
        validation_targets = targets[validation_mask]
        test_targets = targets[test_mask]
        train_dates = fold["target_dates"][train_mask]
        validation_dates = fold["target_dates"][validation_mask]
        test_dates = fold["target_dates"][test_mask]

        bootstrap_indices = _block_bootstrap_indices(
            test_dates,
            test_targets,
            block_days,
            bootstrap_resamples,
            np.random.default_rng(2026 + fold_number),
        )
        fold_metadata.append(
            {
                "name": fold["name"],
                "train_samples": int(train_mask.sum()),
                "validation_samples": int(validation_mask.sum()),
                "test_samples": int(test_mask.sum()),
                "train_target_start": str(train_dates.min().date()),
                "train_target_end": str(train_dates.max().date()),
                "validation_target_start": str(validation_dates.min().date()),
                "validation_target_end": str(validation_dates.max().date()),
                "test_target_start": str(test_dates.min().date()),
                "test_target_end": str(
                    (test_dates.max() + pd.Timedelta(days=HORIZON_DAYS - 1)).date()
                ),
                "test_label_counts": {
                    target_name: {
                        "negative": int(
                            (targets[test_mask, :, target_index] == 0).sum()
                        ),
                        "positive": int(
                            (targets[test_mask, :, target_index] == 1).sum()
                        ),
                    }
                    for target_index, target_name in enumerate(TARGET_NAMES)
                },
                **(
                    {
                        "held_out_year": fold["held_out_year"],
                        "monsoon_start": fold["monsoon_start"],
                        "monsoon_end": fold["monsoon_end"],
                        "gap_days": fold["gap_days"],
                    }
                    if "held_out_year" in fold
                    else {}
                ),
            }
        )

        for seed in range(seeds):
            np.random.seed(seed)
            torch.manual_seed(seed)
            normalized_train, normalized_parts, _, _ = _standardize(
                train_windows, [validation_windows, test_windows]
            )
            normalized_validation, normalized_test = normalized_parts
            seed_targets = targets

            predictions = {
                "Constant forecast": constant_forecast(
                    train_targets, test_targets
                ),
                "Month climatology": month_climatology_forecast(
                    train_targets,
                    test_targets,
                    train_dates.month.to_numpy(),
                    test_dates.month.to_numpy(),
                ),
                "Logistic regression": logistic_regression_forecast(
                    windows,
                    seed_targets,
                    train_mask,
                    test_mask,
                    fold["target_dates"],
                    random_state=seed,
                ),
            }
            predictions["GRU (no graph)"] = _train_gru(
                normalized_train,
                train_targets,
                normalized_validation,
                validation_targets,
                normalized_test,
                seed,
                epochs,
                batch_size,
            )
            stgcn_uncalibrated, stgcn_calibrated = _train_stgcn(
                normalized_train,
                train_targets,
                normalized_validation,
                validation_targets,
                normalized_test,
                seed,
                epochs,
                batch_size,
            )
            predictions["Bayesian STGCN (uncalibrated)"] = stgcn_uncalibrated
            predictions["Bayesian STGCN (temperature scaled)"] = stgcn_calibrated

            for method, probability in predictions.items():
                records[method].append(
                    {
                        "fold": fold["name"],
                        "seed": seed,
                        "targets": test_targets,
                        "probabilities": probability,
                        "bootstrap_indices": bootstrap_indices,
                    }
                )
            print(
                f"Completed fold={fold['name']} seed={seed} "
                f"({fold_number + 1}/{len(folds)} folds)"
            )

    summary_rng = np.random.default_rng(7411)
    results, bootstrap_metadata = _summarize(
        records,
        [fold["name"] for fold in folds],
        seeds,
        bootstrap_resamples,
        summary_rng,
    )
    output = {
        "experiment": {
            "mode": "leave-one-year-out" if mode == "leave-one-year-out" else "standard",
            "seeds": list(range(seeds)),
            "seed_count": seeds,
            "epochs": epochs,
            "batch_size": batch_size,
            "block_days": block_days,
            "bootstrap_resamples": bootstrap_resamples,
            "metric_bootstrap": bootstrap_metadata,
            "roc_auc_aggregation": (
                "ROC-AUC is undefined for a fold/bootstrap resample containing one "
                "class; undefined values are omitted from the aggregate."
            ),
            "metrics": [
                "Brier score",
                "Expected Calibration Error",
                "ROC-AUC",
            ],
            "target_definition": (
                "Flood/waterlogging and salinity are weather/soil-moisture proxy "
                "targets; thresholds are estimated on each fold's training samples only."
            ),
        },
        "folds": fold_metadata,
        "results": results,
    }
    _write_outputs(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("standard", "leave-one-year-out"),
        default="standard",
        help="Use the chronological split or hold out each Jun-Oct monsoon.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of seeds to run, using seed values 0 through N-1.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
    )
    parser.add_argument("--block-days", type=int, default=BLOCK_DAYS)
    args = parser.parse_args()
    run_experiments(
        seeds=args.seeds,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        bootstrap_resamples=args.bootstrap_resamples,
        block_days=args.block_days,
    )


if __name__ == "__main__":
    main()
