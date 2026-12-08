"""Interactive Indus Punjab hydro-risk scenario dashboard."""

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
PRESETS = {
    "Custom": None,
    "Monsoon surge": (100.0, 10.0),
    "Dry conditions": (5.0, 0.0),
    "Canal release": (25.0, 35.0),
}


def _apply_preset() -> None:
    preset = PRESETS[st.session_state["scenario_preset"]]
    if preset is not None:
        st.session_state["rainfall_mm"], st.session_state["irrigation_mm"] = preset


def _mark_custom() -> None:
    st.session_state["scenario_preset"] = "Custom"


@st.cache_data(show_spinner=False)
def _load_dataset(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(show_spinner=False)
def _load_metrics(path: str, modified_ns: int) -> dict | None:
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading trained hydro model...")
def _load_model(path: str, modified_ns: int):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["feature_columns"] != FEATURES or checkpoint["node_order"] != NODES:
        raise ValueError("Model checkpoint feature or node order does not match the app")
    model = BayesianHydroSTGCN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    adjacency = torch.tensor(checkpoint["adjacency"], dtype=torch.float32)
    return model, checkpoint, adjacency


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
                "_flood_low": float(flood[0]),
                "_flood_high": float(flood[2]),
                "_salinity_low": float(salinity[0]),
                "_salinity_high": float(salinity[2]),
            }
        )
    return (
        pd.DataFrame(rows)
        .set_index("Basin node")
        .reindex(NODES)
        .rename_axis("Basin node")
        .reset_index()
    )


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

    grid = ordered.pivot(index="date", columns="node", values=FEATURES).reindex(
        index=dates.iloc[-14:],
        columns=pd.MultiIndex.from_product([FEATURES, NODES]),
    )
    if grid.isna().any().any():
        raise ValueError("Dataset must have complete feature values for all four nodes")

    values = grid.to_numpy(dtype=np.float32).reshape(14, len(FEATURES), len(NODES))
    values = values.transpose(0, 2, 1)
    last = values[-1]
    upstream = NODES.index("Okara_Upstream")
    rain_index = FEATURES.index("precipitation_sum")
    balance_index = FEATURES.index("water_balance")
    rainfall_delta = rainfall_mm - float(last[upstream, rain_index])
    last[upstream, rain_index] = rainfall_mm
    last[upstream, balance_index] += rainfall_delta

    shallow_index = FEATURES.index("soil_moisture_0_to_7cm")
    deep_index = FEATURES.index("soil_moisture_7_to_28cm")
    last[:, balance_index] += irrigation_mm
    last[:, shallow_index] = np.clip(
        last[:, shallow_index] + 0.5 * irrigation_mm / (1000 * 0.07), 0, 0.65
    )
    last[:, deep_index] = np.clip(
        last[:, deep_index] + 0.25 * irrigation_mm / (1000 * 0.21), 0, 0.65
    )
    return values


def _trained_scenarios(
    data: pd.DataFrame,
    rainfall_mm: float,
    irrigation_mm: float,
    model: BayesianHydroSTGCN,
    checkpoint: dict,
    adjacency: torch.Tensor,
) -> pd.DataFrame:
    scenario = _scenario_features(data, rainfall_mm, irrigation_mm)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    normalized = (scenario - mean) / scale
    x = torch.from_numpy(normalized).unsqueeze(0)
    mean_logits, std_logits = model.predict_with_uncertainty(
        x, adjacency, num_samples=50
    )
    mean_logits = mean_logits[0].numpy()
    std_logits = std_logits[0].numpy()
    temperatures = np.asarray(
        checkpoint.get("temperatures", [1.0, 1.0]), dtype=np.float32
    )
    if (
        temperatures.shape != (mean_logits.shape[-1],)
        or not np.isfinite(temperatures).all()
        or (temperatures <= 0).any()
    ):
        raise ValueError("Checkpoint temperatures must be positive, finite, and per target")

    def sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))

    median = sigmoid(mean_logits / temperatures)
    lower = sigmoid((mean_logits - 1.96 * std_logits) / temperatures)
    upper = sigmoid((mean_logits + 1.96 * std_logits) / temperatures)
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
    return (
        pd.DataFrame(rows)
        .set_index("Basin node")
        .reindex(NODES)
        .rename_axis("Basin node")
        .reset_index()
    )


def _plot_risks(results: pd.DataFrame) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(NODES))
    width = 0.36
    flood = results["Flood risk"].to_numpy()
    salinity = results["Salinity risk"].to_numpy()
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
        positions - width / 2,
        flood * 100,
        width,
        yerr=flood_errors * 100,
        capsize=3,
        label="Flood risk",
        color="#2878B5",
    )
    axis.bar(
        positions + width / 2,
        salinity * 100,
        width,
        yerr=salinity_errors * 100,
        capsize=3,
        label="Salinity risk",
        color="#E07B39",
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


def _plot_comparison(current: pd.DataFrame, baseline: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    positions = np.arange(len(NODES))
    width = 0.34
    for axis, risk, lower_key, upper_key, color in (
        (axes[0], "Flood risk", "_flood_low", "_flood_high", "#2878B5"),
        (axes[1], "Salinity risk", "_salinity_low", "_salinity_high", "#E07B39"),
    ):
        for offset, result, label, alpha in (
            (-width / 2, baseline, "Observed-weather baseline", 0.42),
            (width / 2, current, "Selected scenario", 1.0),
        ):
            probability = result[risk].to_numpy()
            error = np.vstack(
                [
                    probability - result[lower_key].to_numpy(),
                    result[upper_key].to_numpy() - probability,
                ]
            )
            axis.bar(
                positions + offset,
                probability * 100,
                width,
                yerr=error * 100,
                capsize=2,
                color=color,
                alpha=alpha,
                label=label,
            )
        axis.set_title(risk)
        axis.set_xticks(positions, NODES)
        axis.tick_params(axis="x", labelrotation=25)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Risk probability (%)")
    axes[0].set_ylim(0, 100)
    axes[1].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22, left=0.10)
    return fig


def _comparison_table(current: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    current_by_node = current.set_index("Basin node").reindex(NODES)
    baseline_by_node = baseline.set_index("Basin node").reindex(NODES)
    comparison = pd.DataFrame(index=NODES)
    comparison.index.name = "Basin node"
    for risk, name in (("Flood risk", "Flood"), ("Salinity risk", "Salinity")):
        scenario = current_by_node[risk]
        reference = baseline_by_node[risk]
        comparison[f"{name} baseline"] = reference
        comparison[f"{name} scenario"] = scenario
        comparison[f"{name} change (pp)"] = (scenario - reference) * 100
    return comparison.reset_index()


def _show_metrics(metrics: dict | None) -> None:
    if metrics is None:
        st.info("No training metrics found. Run `python src/train.py` to train the model.")
        return
    st.caption(
        "Held-out scores evaluate weather/soil-moisture proxy labels, not independently "
        "observed flood or salinity events."
    )
    uncalibrated = metrics.get("uncalibrated", metrics.get("targets", {}))
    calibrated = metrics.get("calibrated", metrics.get("targets", {}))
    temperatures = metrics.get("temperatures", {})
    columns = st.columns(2)
    for column, target in zip(columns, ("flood_waterlogging", "salinity")):
        column.markdown(f"#### {target.replace('_', ' ').title()}")
        for label, metric_set in (
            ("Uncalibrated", uncalibrated),
            ("Temperature calibrated", calibrated),
        ):
            target_metrics = metric_set.get(target)
            if target_metrics is None:
                continue
            column.markdown(f"**{label}**")
            metric_columns = column.columns(3)
            metric_columns[0].metric(
                "Brier score", f"{target_metrics['brier_score']:.3f}"
            )
            metric_columns[1].metric(
                "Expected calibration error",
                f"{target_metrics['expected_calibration_error']:.3f}",
                help="Equal-width-bin ECE; lower is better calibrated.",
            )
            metric_columns[2].metric("ROC-AUC", f"{target_metrics['roc_auc']:.3f}")
        if target in temperatures:
            column.metric("Fitted temperature", f"{temperatures[target]:.3f}")


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {max-width: 1500px; padding-top: 1.6rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(39, 93, 133, .08), rgba(39, 93, 133, .02));
            border: 1px solid rgba(39, 93, 133, .13);
            padding: 1rem 1.1rem;
            border-radius: 14px;
        }
        [data-testid="stTabs"] button {font-weight: 600;}
        .hero-kicker {color:#2878B5; font-weight:700; letter-spacing:.12em;
            text-transform:uppercase; font-size:.78rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Indus Punjab Hydro Simulator",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_styles()
    st.markdown('<div class="hero-kicker">Indus Basin · Punjab</div>', unsafe_allow_html=True)
    st.title("Hydro-risk studio")
    st.caption(
        "Explore rainfall and canal scenarios across four connected nodes. "
        "Results are research proxies, not operational forecasts."
    )

    trained = CHECKPOINT_PATH.exists()
    dataset = None
    if DATA_PATH.exists():
        dataset = _load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    if trained and dataset is None:
        st.error(f"Required prediction data not found: {DATA_PATH}")
        return
    if trained:
        model, checkpoint, adjacency = _load_model(
            str(CHECKPOINT_PATH), CHECKPOINT_PATH.stat().st_mtime_ns
        )

    observed_rainfall = 0.0
    et0 = {node: 5.0 for node in NODES}
    latest_date = "Not available"
    record_count = 0
    if dataset is not None:
        latest_date = str(dataset["date"].max().date())
        record_count = len(dataset)
        latest = dataset[dataset["date"] == dataset["date"].max()]
        observed_upstream = latest.loc[
            latest["node"] == "Okara_Upstream", "precipitation_sum"
        ]
        if not observed_upstream.empty:
            observed_rainfall = float(observed_upstream.iloc[0])
        if "et0_fao_evapotranspiration" in dataset.columns:
            means = dataset.groupby("node")["et0_fao_evapotranspiration"].mean()
            et0 = {node: float(means.get(node, 5.0)) for node in NODES}

    if "scenario_preset" not in st.session_state:
        st.session_state["scenario_preset"] = "Custom"
    if "rainfall_mm" not in st.session_state:
        st.session_state["rainfall_mm"] = 25.0
    if "irrigation_mm" not in st.session_state:
        st.session_state["irrigation_mm"] = 10.0

    with st.sidebar:
        st.markdown("### Scenario controls")
        st.selectbox(
            "Quick preset",
            list(PRESETS),
            key="scenario_preset",
            on_change=_apply_preset,
            help="Choose a starting point, then fine-tune either control.",
        )
        rainfall_mm = st.slider(
            "Upstream daily rainfall (mm)",
            min_value=0.0,
            max_value=200.0,
            step=1.0,
            key="rainfall_mm",
            on_change=_mark_custom,
        )
        irrigation_mm = st.slider(
            "Canal irrigation (mm/day equivalent)",
            min_value=0.0,
            max_value=50.0,
            step=1.0,
            key="irrigation_mm",
            on_change=_mark_custom,
        )
        compare_baseline = st.toggle(
            "Compare with observed-weather baseline",
            value=True,
            help="Compares the selected scenario with latest observed rainfall and zero added irrigation.",
        )
        st.divider()
        st.caption(f"Latest dataset date: **{latest_date}**")
        st.caption("Model uncertainty: 50 Monte Carlo dropout passes")

    if trained:
        results = _trained_scenarios(
            dataset, rainfall_mm, irrigation_mm, model, checkpoint, adjacency
        )
    else:
        st.warning(
            "Synthetic fallback active: these illustrative scenario probabilities "
            "are generated by `_posterior_scenarios`, not by a trained model. Run "
            "`python src/train.py` to activate model inference."
        )
        results = _posterior_scenarios(rainfall_mm, irrigation_mm, et0)

    baseline_results = None
    if compare_baseline:
        if trained:
            baseline_results = _trained_scenarios(
                dataset, observed_rainfall, 0.0, model, checkpoint, adjacency
            )
        else:
            baseline_results = _posterior_scenarios(observed_rainfall, 0.0, et0)

    if trained:
        st.info(
            "Model predictions use proxy targets derived from weather and soil moisture. "
            "Rainfall/irrigation scenario adjustments are assumptions; they are not validated interventions."
        )

    flood_node = results.loc[results["Flood risk"].idxmax()]
    salinity_node = results.loc[results["Salinity risk"].idxmax()]
    kpi_columns = st.columns(2)
    kpi_columns[0].metric(
        "Peak flood proxy",
        f"{flood_node['Flood risk']:.1%}",
        flood_node["Basin node"],
        help=f"95% interval: {flood_node['Flood 95% CI']}",
    )
    kpi_columns[1].metric(
        "Peak salinity proxy",
        f"{salinity_node['Salinity risk']:.1%}",
        salinity_node["Basin node"],
        help=f"95% interval: {salinity_node['Salinity 95% CI']}",
    )
    scenario_columns = st.columns(2)
    scenario_columns[0].metric("Scenario rainfall", f"{rainfall_mm:.0f} mm")
    scenario_columns[1].metric("Canal irrigation", f"{irrigation_mm:.0f} mm/day")

    overview_tab, compare_tab, quality_tab = st.tabs(
        ["Overview", "Scenario comparison", "Model & data"]
    )
    with overview_tab:
        st.subheader("Node risk summary")
        display_columns = [
            "Basin node",
            "Flood risk",
            "Flood 95% CI",
            "Salinity risk",
            "Salinity 95% CI",
        ]
        st.dataframe(
            results[display_columns].style.format(
                {"Flood risk": "{:.1%}", "Salinity risk": "{:.1%}"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download scenario results",
            data=results[display_columns].to_csv(index=False).encode("utf-8"),
            file_name="indus_hydro_scenario.csv",
            mime="text/csv",
            width="stretch",
        )
        st.subheader("Risk by basin node")
        st.pyplot(_plot_risks(results), clear_figure=True)
        st.caption(
            "Node ordering follows the assumed upstream-to-downstream sequence. "
            "Intervals represent model/prior uncertainty, not event-frequency confidence limits."
        )

    with compare_tab:
        st.subheader("Scenario impact")
        if baseline_results is None:
            st.info("Enable baseline comparison in the sidebar to see scenario changes.")
        else:
            st.caption(
                f"Reference: observed upstream rainfall ({observed_rainfall:.1f} mm) "
                "and no added canal irrigation."
            )
            comparison = _comparison_table(results, baseline_results)
            st.dataframe(
                comparison.style.format(
                    {
                        "Flood baseline": "{:.1%}",
                        "Flood scenario": "{:.1%}",
                        "Flood change (pp)": "{:+.1f}",
                        "Salinity baseline": "{:.1%}",
                        "Salinity scenario": "{:.1%}",
                        "Salinity change (pp)": "{:+.1f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            st.pyplot(
                _plot_comparison(results, baseline_results), clear_figure=True
            )

    with quality_tab:
        st.subheader("Model quality")
        metrics = (
            _load_metrics(str(METRICS_PATH), METRICS_PATH.stat().st_mtime_ns)
            if METRICS_PATH.exists()
            else None
        )
        if metrics is not None:
            _show_metrics(metrics)
            with st.expander("Proxy target definitions and evaluation split"):
                st.write(metrics["target_definition"])
                st.json(metrics["split"])
                if "training" in metrics:
                    st.json(metrics["training"])
                st.json(metrics["thresholds_by_node"])
            st.download_button(
                "Download model metrics",
                data=json.dumps(metrics, indent=2),
                file_name="bayeshydro_metrics.json",
                mime="application/json",
            )
        else:
            _show_metrics(None)

        st.subheader("Data coverage")
        data_columns = st.columns(3)
        data_columns[0].metric("Daily node records", f"{record_count:,}")
        data_columns[1].metric("Basin nodes", str(len(NODES)))
        data_columns[2].metric("Latest observation", latest_date)
        st.caption(
            "Source: Open-Meteo Archive API. Training labels are weather/soil-moisture "
            "proxies because observed flood and salinity event labels are not included."
        )


if __name__ == "__main__":
    main()
