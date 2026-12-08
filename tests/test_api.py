import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _assert_valid_nodes(nodes: list[dict]) -> None:
    assert len(nodes) == 4
    for node in nodes:
        assert set(node) == {"node", "flood", "salinity"}
        for risk_name in ("flood", "salinity"):
            interval = node[risk_name]
            assert set(interval) == {"lo", "med", "hi"}
            assert 0 <= interval["lo"] <= interval["med"] <= interval["hi"] <= 1


def test_predict_returns_ordered_probability_intervals(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={"rainfall_mm": 35.0, "irrigation_mm": 12.0},
    )

    assert response.status_code == 200
    body = response.json()
    _assert_valid_nodes(body["nodes"])
    assert [node["node"] for node in body["nodes"]] == [
        "Okara_Upstream",
        "Sahiwal_Central",
        "Pakpattan_Sutlej",
        "Vehari_Downstream",
    ]


def test_grid_returns_every_cartesian_combination_and_node(client: TestClient) -> None:
    rain_values = [index * 12.5 for index in range(13)]
    irrigation_values = [index * 10.0 for index in range(7)]

    response = client.post(
        "/grid",
        json={
            "rain_values": rain_values,
            "irrigation_values": irrigation_values,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["rain_values"] == rain_values
    assert body["irrigation_values"] == irrigation_values
    assert len(body["scenarios"]) == len(rain_values) * len(irrigation_values)
    assert [
        (scenario["rainfall_mm"], scenario["irrigation_mm"])
        for scenario in body["scenarios"]
    ] == [
        (rainfall, irrigation)
        for rainfall in rain_values
        for irrigation in irrigation_values
    ]
    for scenario in body["scenarios"]:
        _assert_valid_nodes(scenario["nodes"])


def test_metrics_and_baselines_routes_return_json(client: TestClient) -> None:
    metrics = client.get("/metrics")
    baselines = client.get("/baselines")

    assert metrics.status_code == 200
    assert isinstance(metrics.json(), dict)
    assert baselines.status_code == 200
    assert isinstance(baselines.json(), dict)


def test_static_dashboard_is_served_at_root(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "BayesHydro-Indus" in response.text
    assert "three.min.js" in response.text
