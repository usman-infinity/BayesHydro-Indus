"""FastAPI service for trained BayesHydro-Indus scenario predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from typing import AsyncIterator

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch

from app import FEATURES, NODES, _scenario_features
from src.models.bayesian_stgcn import BayesianHydroSTGCN

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = ROOT / "models" / "bayeshydro_stgcn.pt"
DATA_PATH = ROOT / "data" / "indus_punjab_hydro_meteo.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"
BASELINES_PATH = ROOT / "models" / "baselines.json"
WEB_PATH = ROOT / "web"
MC_SAMPLES = 50


class PredictRequest(BaseModel):
    rainfall_mm: float
    irrigation_mm: float


class GridRequest(BaseModel):
    rain_values: list[float]
    irrigation_values: list[float]


class RiskInterval(BaseModel):
    lo: float
    med: float
    hi: float


class NodePrediction(BaseModel):
    node: str
    flood: RiskInterval
    salinity: RiskInterval


class PredictResponse(BaseModel):
    nodes: list[NodePrediction]


class GridScenario(BaseModel):
    rainfall_mm: float
    irrigation_mm: float
    nodes: list[NodePrediction]


class GridResponse(BaseModel):
    rain_values: list[float]
    irrigation_values: list[float]
    scenarios: list[GridScenario]


def _load_checkpoint() -> tuple[BayesianHydroSTGCN, dict, torch.Tensor]:
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=True
    )
    if checkpoint["feature_columns"] != FEATURES or checkpoint["node_order"] != NODES:
        raise ValueError("Model checkpoint feature or node order does not match the app")
    model = BayesianHydroSTGCN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    adjacency = torch.tensor(checkpoint["adjacency"], dtype=torch.float32)
    return model, checkpoint, adjacency


def _load_latest_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["date"])
    missing_columns = {"date", "node", *FEATURES} - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )
    latest_dates = pd.DatetimeIndex(data["date"].dropna().unique()).sort_values()[-14:]
    if len(latest_dates) != 14:
        raise ValueError("At least 14 daily records are required for prediction")
    latest = data.loc[data["date"].isin(latest_dates)].copy()
    if latest.duplicated(["date", "node"]).any():
        raise ValueError("Dataset must not contain duplicate date/node rows")
    # Validate that the selected observations form a complete four-node input grid.
    _scenario_features(latest, rainfall_mm=0.0, irrigation_mm=0.0)
    return latest


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    model, checkpoint, adjacency = _load_checkpoint()
    latest_data = _load_latest_data()
    feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    feature_scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    if (
        feature_mean.shape != (len(FEATURES),)
        or feature_scale.shape != (len(FEATURES),)
        or not np.isfinite(feature_mean).all()
        or not np.isfinite(feature_scale).all()
        or (feature_scale <= 0).any()
    ):
        raise ValueError("Checkpoint normalization values are invalid")
    temperatures = np.asarray(
        checkpoint.get("temperatures", [1.0, 1.0]), dtype=np.float32
    )
    if (
        temperatures.shape != (2,)
        or not np.isfinite(temperatures).all()
        or (temperatures <= 0).any()
    ):
        raise ValueError("Checkpoint temperatures must be positive and per target")

    application.state.model = model
    application.state.checkpoint = checkpoint
    application.state.adjacency = adjacency
    application.state.latest_data = latest_data
    application.state.feature_mean = feature_mean
    application.state.feature_scale = feature_scale
    application.state.temperatures = temperatures
    application.state.inference_lock = threading.Lock()
    yield


app = FastAPI(title="BayesHydro-Indus API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _format_nodes(
    mean_logits: np.ndarray,
    std_logits: np.ndarray,
    node_order: list[str],
) -> list[dict]:
    lower = _sigmoid(mean_logits - 1.96 * std_logits)
    median = _sigmoid(mean_logits)
    upper = _sigmoid(mean_logits + 1.96 * std_logits)
    return [
        {
            "node": node,
            "flood": {
                "lo": float(lower[index, 0]),
                "med": float(median[index, 0]),
                "hi": float(upper[index, 0]),
            },
            "salinity": {
                "lo": float(lower[index, 1]),
                "med": float(median[index, 1]),
                "hi": float(upper[index, 1]),
            },
        }
        for index, node in enumerate(node_order)
    ]


def _predict_scenarios(
    request: Request,
    scenarios: list[tuple[float, float]],
) -> list[list[dict]]:
    if not scenarios:
        return []
    if not all(
        np.isfinite(rainfall) and np.isfinite(irrigation)
        for rainfall, irrigation in scenarios
    ):
        raise HTTPException(
            status_code=422, detail="Scenario values must be finite numbers"
        )

    state = request.app.state
    windows = np.stack(
        [
            _scenario_features(state.latest_data, rainfall, irrigation)
            for rainfall, irrigation in scenarios
        ]
    )
    normalized = (windows - state.feature_mean) / state.feature_scale
    inputs = torch.from_numpy(normalized.astype(np.float32, copy=False))
    with state.inference_lock:
        mean_logits, std_logits = state.model.predict_with_uncertainty(
            inputs,
            state.adjacency,
            num_samples=MC_SAMPLES,
        )
    mean_array = mean_logits.cpu().numpy()
    std_array = std_logits.cpu().numpy()
    if (
        mean_array.shape != (len(scenarios), len(NODES), 2)
        or std_array.shape != mean_array.shape
    ):
        raise RuntimeError("Model returned predictions with an unexpected shape")
    temperatures = state.temperatures[None, None, :]
    mean_array = mean_array / temperatures
    std_array = std_array / temperatures
    node_order = state.checkpoint["node_order"]
    return [
        _format_nodes(mean_array[index], std_array[index], node_order)
        for index in range(len(scenarios))
    ]


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> dict:
    nodes = _predict_scenarios(
        request, [(payload.rainfall_mm, payload.irrigation_mm)]
    )[0]
    return {"nodes": nodes}


@app.post("/grid", response_model=GridResponse)
def predict_grid(payload: GridRequest, request: Request) -> dict:
    if not payload.rain_values or not payload.irrigation_values:
        raise HTTPException(
            status_code=422, detail="rain_values and irrigation_values must be non-empty"
        )
    if not all(
        np.isfinite(value)
        for value in [*payload.rain_values, *payload.irrigation_values]
    ):
        raise HTTPException(
            status_code=422, detail="Grid values must be finite numbers"
        )

    scenarios = [
        (rainfall, irrigation)
        for rainfall in payload.rain_values
        for irrigation in payload.irrigation_values
    ]
    predictions = _predict_scenarios(request, scenarios)
    formatted = [
        {
            "rainfall_mm": rainfall,
            "irrigation_mm": irrigation,
            "nodes": nodes,
        }
        for (rainfall, irrigation), nodes in zip(scenarios, predictions)
    ]
    return {
        "rain_values": payload.rain_values,
        "irrigation_values": payload.irrigation_values,
        "scenarios": formatted,
    }


@app.get("/metrics")
def get_metrics() -> JSONResponse:
    if not METRICS_PATH.is_file():
        raise HTTPException(status_code=404, detail="Model metrics are unavailable")
    return JSONResponse(content=json.loads(METRICS_PATH.read_text(encoding="utf-8")))


@app.get("/baselines")
def get_baselines() -> JSONResponse:
    if not BASELINES_PATH.is_file():
        raise HTTPException(status_code=404, detail="Baseline metrics are unavailable")
    return JSONResponse(
        content=json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    )


if WEB_PATH.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_PATH), html=True), name="web")
