"""Download daily hydro-meteorological data for four Punjab basin nodes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
TIMEZONE = "Asia/Karachi"
OUTPUT_PATH = Path(__file__).resolve().parent / "indus_punjab_hydro_meteo.csv"

NODES = {
    "Okara_Upstream": (30.8081, 73.4458),
    "Sahiwal_Central": (30.6682, 73.1114),
    "Pakpattan_Sutlej": (30.3410, 73.3866),
    "Vehari_Downstream": (30.0452, 72.3489),
}

DAILY_VARIABLES = (
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "temperature_2m_mean",
)
HOURLY_VARIABLES = ("soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm")


def _column(payload: dict, section: str, name: str) -> list:
    data = payload.get(section)
    if not isinstance(data, dict) or name not in data:
        raise ValueError(f"Open-Meteo response is missing {section}.{name}")
    return data[name]


def fetch_node(
    session: requests.Session, node_name: str, latitude: float, longitude: float
) -> pd.DataFrame:
    """Fetch one node, reducing hourly soil moisture to local-day means."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": TIMEZONE,
    }
    response = session.get(API_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()

    daily_times = _column(payload, "daily", "time")
    daily = pd.DataFrame({"date": pd.to_datetime(daily_times, errors="raise")})
    for variable in DAILY_VARIABLES:
        values = _column(payload, "daily", variable)
        if len(values) != len(daily):
            raise ValueError(f"Open-Meteo returned a mismatched {variable} series")
        daily[variable] = values

    hourly_times = _column(payload, "hourly", "time")
    hourly = pd.DataFrame({"time": pd.to_datetime(hourly_times, errors="raise")})
    for variable in HOURLY_VARIABLES:
        values = _column(payload, "hourly", variable)
        if len(values) != len(hourly):
            raise ValueError(f"Open-Meteo returned a mismatched {variable} series")
        hourly[variable] = values

    hourly["date"] = hourly["time"].dt.normalize()
    daily_soil_moisture = (
        hourly.groupby("date", as_index=False)[list(HOURLY_VARIABLES)].mean()
    )
    result = daily.merge(daily_soil_moisture, on="date", how="left", validate="one_to_one")
    result.insert(1, "node", node_name)
    result.insert(2, "latitude", latitude)
    result.insert(3, "longitude", longitude)
    result["water_balance"] = (
        result["precipitation_sum"] - result["et0_fao_evapotranspiration"]
    )
    return result


def main() -> None:
    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(("GET",)),
    )
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        frames = [
            fetch_node(session, node, latitude, longitude)
            for node, (latitude, longitude) in NODES.items()
        ]

    data = pd.concat(frames, ignore_index=True)
    columns = [
        "date",
        "node",
        "latitude",
        "longitude",
        *DAILY_VARIABLES,
        *HOURLY_VARIABLES,
        "water_balance",
    ]
    data = data[columns]
    data.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(data):,} daily node records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
