"""Train the hydro STGCN on weather-derived proxy targets.

The downloaded archive contains no observed flood or salinity labels. Training
targets are therefore explicitly derived proxies and the held-out metrics
evaluate those proxies, not independently verified events.
"""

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

from src.evaluation.calibration import brier_score, expected_calibration_error, roc_auc
from src.models.bayesian_stgcn import BayesianHydroSTGCN

DATA_PATH = ROOT / "data" / "indus_punjab_hydro_meteo.csv"
MODEL_DIR = ROOT / "models"
CHECKPOINT_PATH = MODEL_DIR / "bayeshydro_stgcn.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"
NODES = [
    "Okara_Upstream",
    "Sahiwal_Central",
    "Pakpattan_Sutlej",
    "Vehari_Downstream",
]
FEATURE_COLUMNS = [
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "water_balance",
]
WINDOW_DAYS = 14
HORIZON_DAYS = 7
TARGET_NAMES = ("flood_waterlogging", "salinity")


def load_daily_grid(path: Path = DATA_PATH) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Load complete daily observations as (days, nodes, features)."""
    data = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "node", *FEATURE_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    data = data[data["node"].isin(NODES)].copy()
    if data.empty:
        raise ValueError("Dataset does not contain any expected basin nodes")
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    expected = pd.MultiIndex.from_product([dates, NODES], names=["date", "node"])
    indexed = data.set_index(["date", "node"]).sort_index()
    indexed = indexed.reindex(expected)
    if indexed[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Dataset must contain complete daily rows for all four nodes")
    if len(dates) < WINDOW_DAYS + HORIZON_DAYS + 30:
        raise ValueError("Dataset is too short for the requested windows and split")
    values = indexed[FEATURE_COLUMNS].to_numpy(dtype=np.float32).reshape(
        len(dates), len(NODES), len(FEATURE_COLUMNS)
    )
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains non-finite feature values")
    return dates, values


def _sliding_windows(
    dates: pd.DatetimeIndex, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, list[float]]]]:
    """Build windows and labels plus horizon-safe 70/10/20 time masks.

    The returned mask rows are train, validation, and test. Samples whose
    target horizon crosses either chronological boundary are left unassigned.
    """
    sample_count = len(dates) - WINDOW_DAYS - HORIZON_DAYS + 1
    starts = np.arange(sample_count)
    windows = np.stack(
        [values[start : start + WINDOW_DAYS] for start in starts], axis=0
    )
    future = np.stack(
        [values[start + WINDOW_DAYS : start + WINDOW_DAYS + HORIZON_DAYS] for start in starts],
        axis=0,
    )

    train_end = int(len(dates) * 0.7)
    validation_end = int(len(dates) * 0.8)
    target_start = starts + WINDOW_DAYS
    target_end = target_start + HORIZON_DAYS - 1
    train_mask = target_end < train_end
    validation_mask = (target_start >= train_end) & (target_end < validation_end)
    test_mask = target_start >= validation_end
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Chronological split produced an empty train, validation, or test set")

    rain_index = FEATURE_COLUMNS.index("precipitation_sum")
    et0_index = FEATURE_COLUMNS.index("et0_fao_evapotranspiration")
    shallow_index = FEATURE_COLUMNS.index("soil_moisture_0_to_7cm")
    deep_index = FEATURE_COLUMNS.index("soil_moisture_7_to_28cm")
    future_rain = future[:, :, :, rain_index].sum(axis=1)
    future_et0 = future[:, :, :, et0_index].mean(axis=1)
    future_shallow = future[:, :, :, shallow_index].mean(axis=1)
    future_deep = future[:, :, :, deep_index].mean(axis=1)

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
    labels = np.zeros((sample_count, len(NODES), 2), dtype=np.float32)
    for node_index in range(len(NODES)):
        flood_rain_threshold = float(
            np.quantile(future_rain[train_mask, node_index], 0.90)
        )
        flood_moisture_threshold = float(
            np.quantile(future_shallow[train_mask, node_index], 0.75)
        )
        salinity_moisture_threshold = float(
            np.quantile(future_deep[train_mask, node_index], 0.25)
        )
        salinity_et0_threshold = float(
            np.quantile(future_et0[train_mask, node_index], 0.75)
        )
        thresholds["flood_waterlogging"]["future_7d_precipitation_q90_mm"].append(
            flood_rain_threshold
        )
        thresholds["flood_waterlogging"]["future_7d_shallow_moisture_q75"].append(
            flood_moisture_threshold
        )
        thresholds["salinity"]["future_7d_deep_moisture_q25"].append(
            salinity_moisture_threshold
        )
        thresholds["salinity"]["future_7d_et0_q75_mm"].append(salinity_et0_threshold)

        labels[:, node_index, 0] = (
            (future_rain[:, node_index] >= flood_rain_threshold)
            & (future_shallow[:, node_index] >= flood_moisture_threshold)
        )
        labels[:, node_index, 1] = (
            (future_deep[:, node_index] <= salinity_moisture_threshold)
            & (future_et0[:, node_index] >= salinity_et0_threshold)
        )

    return (
        windows,
        labels,
        np.stack((train_mask, validation_mask, test_mask), axis=0),
        thresholds,
    )


def _adjacency() -> np.ndarray:
    """Encode the assumed directed chain from upstream to downstream nodes."""
    matrix = np.zeros((len(NODES), len(NODES)), dtype=np.float32)
    for source in range(len(NODES) - 1):
        matrix[source + 1, source] = 1.0
    return matrix


def _fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit a positive scalar temperature by minimizing validation BCE."""
    logits = logits.reshape(-1)
    targets = targets.reshape(-1)
    if logits.shape != targets.shape or logits.numel() == 0:
        raise ValueError("logits and targets must be non-empty and have matching shapes")
    log_temperature = nn.Parameter(torch.zeros((), dtype=logits.dtype))
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.1, max_iter=100, line_search_fn="strong_wolfe"
    )
    lower_bound = float(np.log(0.05))
    upper_bound = float(np.log(20.0))

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.clamp(lower_bound, upper_bound).exp()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits / temperature, targets
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = log_temperature.detach().clamp(lower_bound, upper_bound).exp()
    return float(temperature.item())


def _binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    truth = np.asarray(targets).reshape(-1).astype(int)
    probability = np.asarray(probabilities).reshape(-1)
    if np.unique(truth).size != 2:
        raise ValueError("Both classes must be present to compute ROC-AUC")
    return {
        "brier_score": brier_score(truth, probability),
        "expected_calibration_error": expected_calibration_error(
            truth, probability, n_bins=10
        ),
        "roc_auc": roc_auc(truth, probability),
        "positive_rate": float(truth.mean()),
    }


def train(
    epochs: int = 20,
    batch_size: int = 64,
    seed: int = 42,
    use_pos_weight: bool = True,
) -> dict:
    """Train, evaluate chronologically, and save the model and metrics."""
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    dates, values = load_daily_grid()
    windows, targets, masks, thresholds = _sliding_windows(dates, values)
    train_mask, validation_mask, test_mask = masks
    train_windows = windows[train_mask]
    validation_windows = windows[validation_mask]
    test_windows = windows[test_mask]
    train_targets = targets[train_mask]
    validation_targets = targets[validation_mask]
    test_targets = targets[test_mask]

    feature_mean = train_windows.mean(axis=(0, 1, 2))
    feature_scale = train_windows.std(axis=(0, 1, 2))
    feature_scale[feature_scale < 1e-6] = 1.0
    train_windows = (train_windows - feature_mean) / feature_scale
    validation_windows = (validation_windows - feature_mean) / feature_scale
    test_windows = (test_windows - feature_mean) / feature_scale

    x_train = torch.from_numpy(train_windows.astype(np.float32))
    y_train = torch.from_numpy(train_targets.astype(np.float32))
    x_validation = torch.from_numpy(validation_windows.astype(np.float32))
    y_validation = torch.from_numpy(validation_targets.astype(np.float32))
    x_test = torch.from_numpy(test_windows.astype(np.float32))
    y_test = torch.from_numpy(test_targets.astype(np.float32))
    adjacency = torch.from_numpy(_adjacency())
    dataset = TensorDataset(x_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    config = {
        "input_features": len(FEATURE_COLUMNS),
        "graph_features": 16,
        "hidden_size": 32,
        "output_features": len(TARGET_NAMES),
        "dropout": 0.25,
    }
    model = BayesianHydroSTGCN(**config)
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

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    patience = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, adjacency)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * batch_x.shape[0]
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(
                model(x_validation, adjacency), y_validation
            ).item()
        train_loss = running_loss / len(dataset)
        print(
            f"epoch {epoch + 1:02d}/{epochs}: "
            f"train_loss={train_loss:.4f} validation_loss={validation_loss:.4f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after {epoch + 1} epochs (patience={patience})")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best validation checkpoint")
    model.load_state_dict(best_state)

    validation_mean_logits, _ = model.predict_with_uncertainty(
        x_validation, adjacency, num_samples=50
    )
    test_mean_logits, _ = model.predict_with_uncertainty(
        x_test, adjacency, num_samples=50
    )
    temperatures = [
        _fit_temperature(
            validation_mean_logits[:, :, target_index].reshape(-1),
            y_validation[:, :, target_index].reshape(-1),
        )
        for target_index in range(len(TARGET_NAMES))
    ]
    uncalibrated_probabilities = torch.sigmoid(test_mean_logits).numpy()
    calibrated_probabilities = torch.sigmoid(
        test_mean_logits / torch.tensor(temperatures, dtype=test_mean_logits.dtype)
    ).numpy()
    metrics = {
        "split": {
            "method": (
                "chronological 70/10/20; each target horizon is wholly contained "
                "within its split; crossing windows are excluded"
            ),
            "train_samples": int(train_mask.sum()),
            "validation_samples": int(validation_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "train_target_start": str(
                dates[int(np.flatnonzero(train_mask)[0]) + WINDOW_DAYS].date()
            ),
            "train_target_end": str(
                dates[
                    int(np.flatnonzero(train_mask)[-1])
                    + WINDOW_DAYS
                    + HORIZON_DAYS
                    - 1
                ].date()
            ),
            "validation_target_start": str(
                dates[int(np.flatnonzero(validation_mask)[0]) + WINDOW_DAYS].date()
            ),
            "validation_target_end": str(
                dates[
                    int(np.flatnonzero(validation_mask)[-1])
                    + WINDOW_DAYS
                    + HORIZON_DAYS
                    - 1
                ].date()
            ),
            "test_target_start": str(
                dates[int(np.flatnonzero(test_mask)[0]) + WINDOW_DAYS].date()
            ),
            "test_target_end": str(dates[-1].date()),
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_run": epoch + 1,
            "early_stopping_patience": patience,
            "best_validation_loss": best_validation_loss,
            "pos_weight_enabled": use_pos_weight,
        },
        "window_days": WINDOW_DAYS,
        "forecast_horizon_days": HORIZON_DAYS,
        "node_order": NODES,
        "target_definition": (
            "Weather/soil-moisture proxy labels, not observed events. Flood/waterlogging: "
            "future 7-day precipitation >= node-specific training q90 AND 7-day mean "
            "0-7 cm moisture >= q75. Salinity: future 7-day mean 7-28 cm moisture <= "
            "node-specific training q25 AND 7-day mean ET0 >= q75."
        ),
        "thresholds_by_node": {
            node: {
                key: value[node_index]
                for target_values in thresholds.values()
                for key, value in target_values.items()
            }
            for node_index, node in enumerate(NODES)
        },
        "temperatures": dict(zip(TARGET_NAMES, temperatures)),
        "uncalibrated": {},
        "calibrated": {},
    }
    y_test_np = y_test.numpy()
    for output_index, target_name in enumerate(TARGET_NAMES):
        metrics["uncalibrated"][target_name] = _binary_metrics(
            y_test_np[:, :, output_index],
            uncalibrated_probabilities[:, :, output_index],
        )
        metrics["calibrated"][target_name] = _binary_metrics(
            y_test_np[:, :, output_index],
            calibrated_probabilities[:, :, output_index],
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_config": config,
        "feature_columns": FEATURE_COLUMNS,
        "feature_mean": feature_mean.tolist(),
        "feature_scale": feature_scale.tolist(),
        "node_order": NODES,
        "adjacency": _adjacency().tolist(),
        "window_days": WINDOW_DAYS,
        "forecast_horizon_days": HORIZON_DAYS,
        "target_names": list(TARGET_NAMES),
        "temperatures": temperatures,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved trained checkpoint: {CHECKPOINT_PATH}")
    print(f"Saved held-out proxy-target metrics: {METRICS_PATH}")
    print("Uncalibrated test metrics:")
    print(json.dumps(metrics["uncalibrated"], indent=2))
    print("Temperature-calibrated test metrics:")
    print(json.dumps(metrics["calibrated"], indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pos-weight",
        action="store_false",
        dest="use_pos_weight",
        help="Train with unweighted binary cross-entropy loss",
    )
    args = parser.parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_pos_weight=args.use_pos_weight,
    )


if __name__ == "__main__":
    main()
