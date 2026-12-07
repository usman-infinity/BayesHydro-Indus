"""Interactive Indus Punjab hydro-risk scenario simulator."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.models.bayesian_stgcn import BayesianHydroSTGCN

ROOT = Path(__file__).resolve().parent
NODES = [
    "Okara_Upstream",
    "Sahiwal_Central",
    "Pakpattan_Sutlej",
    "Vehari_Downstream",
]
FEATURES = [
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "water_balance",
]
DATA_PATH = ROOT / "data" / "indus_punjab_hydro_meteo.csv"
CHECKPOINT_PATH = ROOT / "models" / "bayeshydro_stgcn.pt"
METRICS_PATH = ROOT / "models" / "metrics.json"


def _posterior_scenarios(
    rainfall_mm: float, irrigation_mm: float, et0: dict[str, float]
) -> pd.DataFrame:
    """Illustrative fallback until a trained proxy-target model is available."""
    rng = np.random.default_rng(2026)
    node_offsets = (-0.15, 0.0, 0.10, 0.22)
    rows = []
    for node, offset in zip(NODES, node_offsets):
        flood_logits = rng.normal(-4.2 + offset, 0.30, size=500)
        flood_logits += rng.normal(0.050, 0.008, size=500) * rainfall_mm
        flood_logits += rng.normal(0.012, 0.004, size=500) * irrigation_mm
        flood_probability = 1 / (1 + np.exp(-flood_logits))

        salinity_logits = rng.normal(-1.1 + offset, 0.35, size=500)
        salinity_logits += rng.normal(-0.025, 0.006, size=500) * rainfall_mm
        salinity_logits += rng.normal(0.035, 0.007, size=500) * irrigation_mm
        salinity_logits += rng.normal(0.12, 0.025, size=500) * (et0[node] - 5.0)
        salinity_probability = 1 / (1 + np.exp(-salinity_logits))

        flood = np.quantile(flood_probability, (0.025, 0.5, 0.975))
        salinity = np.quantile(salinity_probability, (0.025, 0.5, 0.975))
        rows.append(
            {
                "Basin node": node,
                "Flood risk": flood[1],
                "Flood 95% CI": f"{flood[0]:.1%} - {flood[2]:.1%}",
                "Salinity risk": salinity[1],
                "Salinity 95% CI": f"{salinity[0]:.1%} - {salinity[2]:.1%}",
            }
        )
    return pd.DataFrame(rows).set_index("Basin node").reindex(NODES).rename_axis(
        "Basin node"
    ).reset_index()


def _scenario_features(
    data: pd.DataFrame, rainfall_mm: float, irrigation_mm: float
) -> np.ndarray:
    """Create one 14-day input window with the selected scenario applied."""
    missing_columns = set(["date", "node", *FEATURES]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    ordered = data.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], errors="raise")
    ordered["node"] = pd.Categorical(ordered["node"], categories=NODES, ordered=True)
    ordered = ordered.sort_values(["date", "node"])
    dates = ordered["date"].drop_duplicates().sort_values()
    if len(dates) < 14:
        raise ValueError("At least 14 daily records are required for prediction")

    grid = (
        ordered.pivot(index="date", columns="node", values=FEATURES)
        .reindex(index=dates.iloc[-14:], columns=pd.MultiIndex.from_product([FEATURES, NODES]))
    )
    if grid.isna().any().any():
        raise ValueError("Dataset must have complete feature values for all four nodes")

    values = grid.to_numpy(dtype=np.float32).reshape(14, len(FEATURES), len(NODES))
    values = values.transpose(0, 2, 1)
    last = values[-1]
    upstream = NODES.index("Okara_Upstream")
    rainfall_delta = rainfall_mm - float(last[upstream, FEATURES.index("precipitation_sum")])
    last[upstream, FEATURES.index("precipitation_sum")] = rainfall_mm
    last[upstream, FEATURES.index("water_balance")] += rainfall_delta

    last[:, FEATURES.index("water_balance")] += irrigation_mm
    last[:, FEATURES.index("soil_moisture_0_to_7cm")] = np.clip(
        last[:, FEATURES.index("soil_moisture_0_to_7cm")]
        + 0.5 * irrigation_mm / (1000 * 0.07),
        0,
        0.65,
    )
    last[:, FEATURES.index("soil_moisture_7_to_28cm")] = np.clip(
        last[:, FEATURES.index("soil_moisture_7_to_28cm")]
        + 0.25 * irrigation_mm / (1000 * 0.21),
        0,
        0.65,
    )
    return values


def _trained_scenarios(
    data: pd.DataFrame, rainfall_mm: float, irrigation_mm: float
) -> pd.DataFrame:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if checkpoint["feature_columns"] != FEATURES or checkpoint["node_order"] != NODES:
        raise ValueError("Model checkpoint feature or node order does not match the app")
    config = checkpoint["model_config"]
    model = BayesianHydroSTGCN(**config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    scenario = _scenario_features(data, rainfall_mm, irrigation_mm)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    normalized = (scenario - mean) / scale
    x = torch.from_numpy(normalized).unsqueeze(0)
    adjacency = torch.tensor(checkpoint["adjacency"], dtype=torch.float32)
    mean_logits, std_logits = model.predict_with_uncertainty(x, adjacency, num_samples=50)
    mean_logits = mean_logits[0].numpy()
    std_logits = std_logits[0].numpy()

    def sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))

    median = sigmoid(mean_logits)
    lower = sigmoid(mean_logits - 1.96 * std_logits)
    upper = sigmoid(mean_logits + 1.96 * std_logits)
    rows = []
    for index, node in enumerate(NODES):
        rows.append(
            {
                "Basin node": node,
                "Flood risk": float(median[index, 0]),
                "Flood 95% CI": f"{lower[index, 0]:.1%} - {upper[index, 0]:.1%}",
                "Salinity risk": float(median[index, 1]),
                "Salinity 95% CI": f"{lower[index, 1]:.1%} - {upper[index, 1]:.1%}",
                "_flood_low": float(lower[index, 0]),
                "_flood_high": float(upper[index, 0]),
                "_salinity_low": float(lower[index, 1]),
                "_salinity_high": float(upper[index, 1]),
            }
        )
    return pd.DataFrame(rows).set_index("Basin node").reindex(NODES).rename_axis(
        "Basin node"
    ).reset_index()


def _plot_risks(results: pd.DataFrame, trained: bool) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(NODES))
    width = 0.36
    flood = results["Flood risk"].to_numpy()
    salinity = results["Salinity risk"].to_numpy()
    flood_errors = None
    salinity_errors = None
    if trained:
        flood_errors = np.vstack(
            [
                flood - results["_flood_low"].to_numpy(),
                results["_flood_high"].to_numpy() - flood,
            ]
        )
        salinity_errors = np.vstack(
            [
                salinity - results["_salinity_low"].to_numpy(),
                results["_salinity_high"].to_numpy() - salinity,
            ]
        )

    axis.bar(
        positions - width / 2, flood * 100, width, yerr=None if flood_errors is None else flood_errors * 100,
        capsize=3, label="Flood risk", color="#2878B5"
    )
    axis.bar(
        positions + width / 2, salinity * 100, width,
        yerr=None if salinity_errors is None else salinity_errors * 100,
        capsize=3, label="Salinity risk", color="#E07B39"
    )
    axis.set_xticks(positions, NODES)
    axis.tick_params(axis="x", labelrotation=25)
    for label in axis.get_xticklabels():
        label.set_ha("right")
    axis.set_ylabel("Risk probability (%)", labelpad=8)
    axis.set_ylim(0, 100)
    axis.legend(title="Risk type", loc="upper right", ncol=2, frameon=False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22, left=0.14)
    return fig


def _show_metrics() -> None:
    if not METRICS_PATH.exists():
        st.info("No training metrics found. Run `python src/train.py` to train the model.")
        return
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.subheader("Held-out proxy-target calibration metrics")
    st.caption(
        "These scores assess labels derived from weather and soil-moisture thresholds, "
        "not independently observed flood or salinity events."
    )
    cols = st.columns(3)
    for column, target in zip(cols, ("flood_waterlogging", "salinity")):
        target_metrics = metrics["targets"][target]
        column.markdown(f"**{target.replace('_', ' ').title()}**")
        column.metric("Brier score", f"{target_metrics['brier_score']:.3f}")
        column.metric("ECE", f"{target_metrics['expected_calibration_error']:.3f}")
        column.metric("ROC-AUC", f"{target_metrics['roc_auc']:.3f}")


def main() -> None:
    st.set_page_config(page_title="Indus Punjab Hydro Simulator", layout="wide")
    st.title("Indus Basin: Punjab Hydro-Risk Scenario Simulator")

    trained = CHECKPOINT_PATH.exists()
    if trained:
        st.warning(
            "Research prototype: the model predicts weather/soil-moisture proxy targets, "
            "not observed event labels. Scenario rainfall and irrigation adjustments are "
            "assumption-based and are not operational forecasts."
        )
    else:
        st.warning(
            "No trained checkpoint is available. The simulator is showing illustrative "
            "prior draws, not model predictions or calibrated risk estimates."
        )

    with st.sidebar:
        st.header("Scenario controls")
        rainfall_mm = st.slider(
            "Upstream daily rainfall (mm)", min_value=0.0, max_value=200.0,
            value=25.0, step=1.0
        )
        irrigation_mm = st.slider(
            "Canal irrigation (mm/day equivalent)", min_value=0.0,
            max_value=50.0, value=10.0, step=1.0
        )

    if trained:
        if not DATA_PATH.exists():
            st.error(f"Required prediction data not found: {DATA_PATH}")
            return
        data = pd.read_csv(DATA_PATH)
        results = _trained_scenarios(data, rainfall_mm, irrigation_mm)
    else:
        et0 = {node: 5.0 for node in NODES}
        if DATA_PATH.exists():
            data = pd.read_csv(DATA_PATH)
            if "et0_fao_evapotranspiration" in data.columns:
                means = data.groupby("node")["et0_fao_evapotranspiration"].mean()
                et0 = {node: float(means.get(node, 5.0)) for node in NODES}
        results = _posterior_scenarios(rainfall_mm, irrigation_mm, et0)

    st.subheader("Risk summaries by basin node")
    display_columns = [
        "Basin node", "Flood risk", "Flood 95% CI", "Salinity risk", "Salinity 95% CI"
    ]
    st.dataframe(
        results[display_columns].style.format(
            {"Flood risk": "{:.1%}", "Salinity risk": "{:.1%}"}
        ),
        width="stretch",
        hide_index=True,
    )
    st.pyplot(_plot_risks(results, trained), clear_figure=True)
    if METRICS_PATH.exists():
        _show_metrics()


if __name__ == "__main__":
    main()
