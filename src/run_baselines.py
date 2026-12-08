"""Train and compare hydro-risk baseline forecasts on the shared holdout."""

from __future__ import annotations

import argparse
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
    evaluate_probability_forecasts,
    logistic_regression_forecast,
    month_climatology_forecast,
)
from src.models.bayesian_stgcn import BayesianHydroSTGCN
from src.train import (
    CHECKPOINT_PATH,
    HORIZON_DAYS,
    METRICS_PATH,
    MODEL_DIR,
    NODES,
    TARGET_NAMES,
    WINDOW_DAYS,
    _sliding_windows,
    load_daily_grid,
)

BASELINES_PATH = MODEL_DIR / "baselines.json"


class HydroGRUBaseline(nn.Module):
    """Per-node GRU with the same hidden size and dropout as the STGCN."""

    def __init__(
        self, input_features: int, hidden_size: int, output_features: int, dropout: float
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, output_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("x must have shape (batch, time, nodes, features)")
        batch, time_steps, nodes, features = x.shape
        per_node = x.permute(0, 2, 1, 3).reshape(
            batch * nodes, time_steps, features
        )
        sequence, _ = self.gru(per_node)
        final_state = self.dropout(sequence[:, -1])
        return self.output(final_state).reshape(batch, nodes, -1)


def _train_gru(
    train_windows: np.ndarray,
    train_targets: np.ndarray,
    test_windows: np.ndarray,
    train_config: dict,
    epochs: int,
    batch_size: int,
    seed: int,
    use_pos_weight: bool,
) -> np.ndarray:
    """Fit the no-graph GRU using the STGCN trainer's optimization recipe."""
    torch.manual_seed(seed)
    train_x = torch.from_numpy(train_windows.astype(np.float32))
    train_y = torch.from_numpy(train_targets.astype(np.float32))
    test_x = torch.from_numpy(test_windows.astype(np.float32))
    dataset = TensorDataset(train_x, train_y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = HydroGRUBaseline(
        input_features=train_config["input_features"],
        hidden_size=train_config["hidden_size"],
        output_features=train_config["output_features"],
        dropout=train_config["dropout"],
    )

    positives = train_targets.sum(axis=(0, 1))
    total = train_targets.shape[0] * train_targets.shape[1]
    negatives = total - positives
    pos_weight = torch.tensor(
        negatives / np.maximum(positives, 1.0), dtype=torch.float32
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight if use_pos_weight else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * batch_x.shape[0]
        print(f"GRU epoch {epoch + 1:02d}/{epochs}: loss={running_loss / len(dataset):.4f}")

    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(test_x)).numpy()


def _markdown_table(rows: list[dict]) -> str:
    columns = ("Baseline", "Target", "Brier", "ECE", "ROC-AUC")
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| {baseline} | {target} | {brier:.4f} | {ece:.4f} | {roc_auc:.4f} |".format(
                **row
            )
        )
    return "\n".join(lines)


def run(epochs: int = 20, batch_size: int = 64, seed: int = 42) -> dict:
    """Evaluate four baselines and include the existing STGCN test metrics."""
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    dates, values = load_daily_grid()
    windows, targets, masks, _ = _sliding_windows(dates, values)
    train_mask, validation_mask, test_mask = masks
    train_windows = windows[train_mask]
    test_windows = windows[test_mask]
    train_targets = targets[train_mask]
    test_targets = targets[test_mask]

    feature_mean = train_windows.mean(axis=(0, 1, 2))
    feature_scale = train_windows.std(axis=(0, 1, 2))
    feature_scale[feature_scale < 1e-6] = 1.0
    normalized_train = (train_windows - feature_mean) / feature_scale
    normalized_test = (test_windows - feature_mean) / feature_scale

    sample_starts = np.arange(len(dates) - WINDOW_DAYS - HORIZON_DAYS + 1)
    target_dates = pd.DatetimeIndex(dates[sample_starts + WINDOW_DAYS])
    train_months = target_dates[train_mask].month.to_numpy()
    test_months = target_dates[test_mask].month.to_numpy()

    with CHECKPOINT_PATH.open("rb") as checkpoint_file:
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    train_config = checkpoint["model_config"]
    if train_config["hidden_size"] != 32 or train_config["dropout"] != 0.25:
        raise ValueError("Expected the trained STGCN hidden size/dropout to match its trainer defaults")
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Existing STGCN metrics not found at {METRICS_PATH}; run python src/train.py first"
        )
    stgcn_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    use_pos_weight = stgcn_metrics.get("training", {}).get(
        "pos_weight_enabled", True
    )

    forecast_map = {
        "Constant forecast": constant_forecast(train_targets, test_targets),
        "Month climatology": month_climatology_forecast(
            train_targets, test_targets, train_months, test_months
        ),
        "Logistic regression": logistic_regression_forecast(
            windows,
            targets,
            train_mask,
            test_mask,
            target_dates,
        ),
        "GRU (no graph)": _train_gru(
            normalized_train,
            train_targets,
            normalized_test,
            train_config,
            epochs,
            batch_size,
            seed,
            use_pos_weight,
        ),
    }

    result_rows = []
    for baseline_name, probabilities in forecast_map.items():
        target_metrics = evaluate_probability_forecasts(
            test_targets, probabilities, TARGET_NAMES
        )
        result_rows.append({"baseline": baseline_name, "targets": target_metrics})

    for metric_section in ("uncalibrated", "calibrated"):
        model_metrics = stgcn_metrics.get(
            metric_section, stgcn_metrics.get("targets")
        )
        if not isinstance(model_metrics, dict):
            raise ValueError(
                f"Existing model metrics are missing section {metric_section}"
            )
        for target in TARGET_NAMES:
            if target not in model_metrics:
                raise ValueError(
                    f"Existing {metric_section} model metrics are missing target {target}"
                )
    for metric_section, baseline_name in (
        ("uncalibrated", "Bayesian STGCN (uncalibrated)"),
        ("calibrated", "Bayesian STGCN (temperature scaled)"),
    ):
        model_metrics = stgcn_metrics.get(metric_section)
        if model_metrics is None:
            model_metrics = stgcn_metrics.get("targets")
        if model_metrics is None:
            raise ValueError(f"Existing model metrics are missing {metric_section} results")
        result_rows.append({"baseline": baseline_name, "targets": model_metrics})

    markdown_rows = []
    for row in result_rows:
        for target in TARGET_NAMES:
            metrics = row["targets"][target]
            markdown_rows.append(
                {
                    "baseline": row["baseline"],
                    "target": target,
                    "brier_score": metrics["brier_score"],
                    "expected_calibration_error": metrics[
                        "expected_calibration_error"
                    ],
                    "roc_auc": metrics["roc_auc"],
                }
            )

    output = {
        "evaluation": {
            "dataset": "data/indus_punjab_hydro_meteo.csv",
            "split": stgcn_metrics["split"],
            "window_days": WINDOW_DAYS,
            "forecast_horizon_days": 7,
            "node_order": NODES,
            "target_definition": stgcn_metrics["target_definition"],
            "metric_source": "src/evaluation/calibration.py",
            "gru_training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "seed": seed,
                "pos_weight_enabled": use_pos_weight,
                "hidden_size": train_config["hidden_size"],
                "dropout": train_config["dropout"],
                "optimizer": "AdamW(lr=0.001, weight_decay=0.0001)",
                "loss": (
                    "BCEWithLogitsLoss with the training split positive weights"
                    if use_pos_weight
                    else "Unweighted BCEWithLogitsLoss"
                ),
            },
        },
        "results": markdown_rows,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BASELINES_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    table = _markdown_table(
        [
            {
                "baseline": row["baseline"],
                "target": row["target"],
                "brier": row["brier_score"],
                "ece": row["expected_calibration_error"],
                "roc_auc": row["roc_auc"],
            }
            for row in markdown_rows
        ]
    )
    print(table)
    print(f"\nSaved combined baseline results to {BASELINES_PATH}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
