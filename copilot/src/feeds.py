"""Live UK meteorological and river-level data connectors (zero external deps).

Sources (both free, public, no API key required):
1. Open-Meteo Forecast API: past 14 days hourly precip/ET0 (for GR4H warm-up)
   + next 72 hours hourly forecast in UTC.
2. UK Environment Agency Flood Monitoring API: live River Ock / Abingdon
   water-level readings and active local flood warnings.

Includes a realistic offline fixture fallback so unit tests and offline demos
work reliably without network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np


# River Ock at Abingdon (NRFA 39081) catchment centroid
DEFAULT_LAT = 51.6710
DEFAULT_LON = -1.2828


@dataclass
class HourlyWeatherFeed:
    """Hourly precipitation, PET, wind gust (mph), and temperature (°C) series."""

    source: str
    lat: float
    lon: float
    fetched_utc: str
    timestamps_utc: list[str]
    precip_mm_h: np.ndarray
    pet_mm_h: np.ndarray
    forecast_start_idx: int
    wind_gust_mph: np.ndarray | None = None
    temp_c: np.ndarray | None = None


@dataclass
class EARiverStatus:
    """Live UK Environment Agency river-level & flood-warning snapshot."""

    source: str
    station_label: str
    river_name: str
    latest_level_m: float | None
    latest_reading_utc: str | None
    active_warnings: list[dict[str, str]]
    note: str = ""


def _http_get_json(url: str, timeout_s: float = 20.0, retries: int = 1) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "FunctionMet-Flood-Copilot/0.1 (info@functionailabs.com)"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as err:
            last_err = err
            if attempt < retries:
                time.sleep(1.5)
    raise last_err if last_err is not None else RuntimeError("HTTP request failed")


def fetch_open_meteo_hourly(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    past_days: int = 14,
    forecast_days: int = 3,
    timeout_s: float = 12.0,
) -> HourlyWeatherFeed:
    """Fetch hourly precipitation & FAO ET0 (past warm-up + 72h forecast) in UTC."""
    params = urllib.parse.urlencode(
        {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "hourly": "precipitation,et0_fao_evapotranspiration,wind_gusts_10m,temperature_2m",
            "wind_speed_unit": "mph",
            "past_days": str(past_days),
            "forecast_days": str(forecast_days),
            "timezone": "UTC",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    data = _http_get_json(url, timeout_s=timeout_s)

    hourly = data["hourly"]
    times: list[str] = hourly["time"]
    precip = np.array(
        [max(0.0, float(v)) if v is not None else 0.0 for v in hourly["precipitation"]],
        dtype=np.float64,
    )
    pet = np.array(
        [
            max(0.0, float(v)) if v is not None else 0.0
            for v in hourly["et0_fao_evapotranspiration"]
        ],
        dtype=np.float64,
    )
    wind_gust = np.array(
        [max(0.0, float(v)) if v is not None else 0.0 for v in hourly.get("wind_gusts_10m", [0.0] * len(times))],
        dtype=np.float64,
    )
    temp_c = np.array(
        [float(v) if v is not None else 10.0 for v in hourly.get("temperature_2m", [10.0] * len(times))],
        dtype=np.float64,
    )

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:00")
    forecast_start_idx = max(0, len(times) - forecast_days * 24)
    for idx, ts in enumerate(times):
        if ts >= now_iso:
            forecast_start_idx = idx
            break

    return HourlyWeatherFeed(
        source="Open-Meteo Live API",
        lat=lat,
        lon=lon,
        fetched_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        timestamps_utc=times,
        precip_mm_h=precip,
        pet_mm_h=pet,
        forecast_start_idx=forecast_start_idx,
        wind_gust_mph=wind_gust,
        temp_c=temp_c,
    )


def fetch_uk_ea_river_status(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    radius_km: float = 15.0,
    preferred_river: str = "Ock",
    timeout_s: float = 20.0,
) -> EARiverStatus:
    """Fetch nearest UK Environment Agency river-level gauge & local flood warnings."""
    st_url = (
        "https://environment.data.gov.uk/flood-monitoring/id/stations"
        f"?lat={lat:.4f}&long={lon:.4f}&dist={radius_km:.1f}&parameter=level"
    )
    st_data = _http_get_json(st_url, timeout_s=timeout_s)
    items = st_data.get("items", [])

    chosen = None
    for item in items:
        rname = str(item.get("riverName", ""))
        if preferred_river.lower() in rname.lower():
            chosen = item
            break
    if chosen is None and items:
        chosen = items[0]

    station_label = "No nearby EA gauge found"
    river_name = preferred_river
    latest_level = None
    latest_time = None

    if chosen is not None:
        station_label = str(chosen.get("label", "Unknown EA Station"))
        river_name = str(chosen.get("riverName", preferred_river))
        station_id = chosen.get("notation") or chosen.get("stationReference")
        if station_id:
            rd_url = (
                f"https://environment.data.gov.uk/flood-monitoring/id/stations/"
                f"{urllib.parse.quote(str(station_id))}/readings?latest"
            )
            rd_data = _http_get_json(rd_url, timeout_s=timeout_s)
            rd_items = rd_data.get("items", [])
            if rd_items:
                latest_level = float(rd_items[0].get("value"))
                latest_time = str(rd_items[0].get("dateTime"))

    # Active flood alerts/warnings near the catchment
    fl_url = (
        "https://environment.data.gov.uk/flood-monitoring/id/floods"
        f"?lat={lat:.4f}&long={lon:.4f}&dist={radius_km:.1f}"
    )
    fl_data = _http_get_json(fl_url, timeout_s=timeout_s)
    warnings = []
    for w in fl_data.get("items", []):
        warnings.append(
            {
                "severity": str(w.get("severity", "Alert")),
                "area": str(w.get("eaAreaName", w.get("description", "Local area"))),
                "description": str(w.get("description", "")),
            }
        )

    return EARiverStatus(
        source="UK Environment Agency Live API",
        station_label=station_label,
        river_name=river_name,
        latest_level_m=latest_level,
        latest_reading_utc=latest_time,
        active_warnings=warnings,
    )


def build_offline_demo_feed(
    scenario: str = "wet_winter_front",
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
) -> tuple[HourlyWeatherFeed, EARiverStatus]:
    """Deterministic Oxfordshire weather + EA gauge fixture for offline runs & tests.

    Scenarios:
      - 'wet_winter_front': wet 14-day antecedent soils + 32 mm 24h frontal rain
      - 'dry_summer_storm': dry 14-day soils + identical 32 mm 24h rain (demonstrates false-alarm suppression)
    """
    past_hours = 14 * 24
    fcst_hours = 72
    total_hours = past_hours + fcst_hours
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_utc = now_utc - timedelta(hours=past_hours)
    timestamps = [
        (start_utc + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00")
        for i in range(total_hours)
    ]

    precip = np.zeros(total_hours, dtype=np.float64)
    pet = np.zeros(total_hours, dtype=np.float64)

    for i in range(total_hours):
        hour_of_day = i % 24
        diurnal = max(0.0, math.sin((hour_of_day - 6) * math.pi / 12.0))
        if scenario == "dry_summer_storm":
            pet[i] = 0.03 + 0.24 * diurnal
        else:
            pet[i] = 0.01 + 0.04 * diurnal

    if scenario == "wet_winter_front":
        # Two prior wet spells over the past 14 days to saturate catchment soils
        precip[60:84] = 1.6
        precip[180:210] = 1.8
        precip[290:312] = 1.2
        ea_level = 1.18
        ea_warnings = [
            {
                "severity": "Flood Alert",
                "area": "River Ock from Watchfield to Abingdon",
                "description": "Low-lying land and roads near the River Ock (demo fixture).",
            }
        ]
    else:
        # Dry summer antecedent period
        precip[120:126] = 0.5
        ea_level = 0.34
        ea_warnings = []

    # Forecast frontal rain pulse (32 mm over 16 hours starting at lead +12 h)
    pulse_profile = np.array(
        [0.6, 1.0, 1.5, 2.2, 3.0, 3.6, 4.0, 3.6, 3.0, 2.5, 2.0, 1.6, 1.2, 0.9, 0.8, 0.5]
    )
    precip[past_hours + 12 : past_hours + 28] = pulse_profile

    if scenario == "wet_winter_front":
        wind_gust = np.full(total_hours, 22.0, dtype=np.float64)
        wind_gust[past_hours + 14 : past_hours + 24] = np.array(
            [32.0, 38.0, 44.0, 47.0, 46.0, 42.0, 37.0, 34.0, 30.0, 27.0]
        )
        temp_c = np.full(total_hours, 5.5, dtype=np.float64)
        temp_c[past_hours + 48 : past_hours + 58] = np.array(
            [2.4, 1.6, 0.8, 0.1, -0.4, -0.6, -0.2, 0.5, 1.4, 2.5]
        )
    else:
        wind_gust = np.full(total_hours, 16.0, dtype=np.float64)
        temp_c = np.full(total_hours, 18.0, dtype=np.float64)

    feed = HourlyWeatherFeed(
        source=f"Offline Demo Fixture ({scenario})",
        lat=lat,
        lon=lon,
        fetched_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        timestamps_utc=timestamps,
        precip_mm_h=precip,
        pet_mm_h=pet,
        forecast_start_idx=past_hours,
        wind_gust_mph=wind_gust,
        temp_c=temp_c,
    )
    ea = EARiverStatus(
        source=f"Offline Demo Fixture ({scenario})",
        station_label="Abingdon (River Ock)",
        river_name="River Ock",
        latest_level_m=ea_level,
        latest_reading_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        active_warnings=ea_warnings,
        note="Offline demonstration fixture used (no live network call).",
    )
    return feed, ea


def build_offline_multimodel_spread() -> dict[str, Any]:
    """Deterministic offline multi-model spread fixture (ECMWF IFS, GFS, ICON)."""
    models = {
        "ECMWF IFS": {"rain_72h_mm": 32.0, "peak_wind_mph": 47.0, "min_temp_c": -0.6},
        "NOAA GFS": {"rain_72h_mm": 28.4, "peak_wind_mph": 43.5, "min_temp_c": 0.2},
        "DWD ICON": {"rain_72h_mm": 34.8, "peak_wind_mph": 49.2, "min_temp_c": -1.1},
    }
    rains = [v["rain_72h_mm"] for v in models.values()]
    winds = [v["peak_wind_mph"] for v in models.values()]
    temps = [v["min_temp_c"] for v in models.values()]
    return {
        "source": "Offline Multi-Model Fixture",
        "horizon_hours": 72,
        "models": models,
        "spread": {
            "rain_72h_range_mm": round(max(rains) - min(rains), 1),
            "peak_wind_range_mph": round(max(winds) - min(winds), 1),
            "min_temp_range_c": round(max(temps) - min(temps), 1),
        },
        "agreement": "MODERATE",
    }


def fetch_multimodel_spread(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    forecast_days: int = 3,
) -> dict[str, Any]:
    """Fetch 72h multi-model NWP spread (ECMWF IFS vs NOAA GFS vs DWD ICON) via Open-Meteo."""
    model_specs = [
        ("ECMWF IFS", "ecmwf_ifs025"),
        ("NOAA GFS", "gfs_seamless"),
        ("DWD ICON", "icon_seamless"),
    ]
    params = urllib.parse.urlencode(
        {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "hourly": "precipitation,wind_gusts_10m,temperature_2m",
            "models": ",".join(code for _, code in model_specs),
            "wind_speed_unit": "mph",
            "forecast_days": str(forecast_days),
            "timezone": "UTC",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    data = _http_get_json(url)
    hourly = data.get("hourly", {})

    models: dict[str, dict[str, float]] = {}
    for label, code in model_specs:
        p_arr = np.array(
            [float(x) if x is not None else 0.0 for x in hourly.get(f"precipitation_{code}", [])],
            dtype=np.float64,
        )
        w_arr = np.array(
            [float(x) if x is not None else 0.0 for x in hourly.get(f"wind_gusts_10m_{code}", [])],
            dtype=np.float64,
        )
        t_arr = np.array(
            [float(x) if x is not None else np.nan for x in hourly.get(f"temperature_2m_{code}", [])],
            dtype=np.float64,
        )
        if len(p_arr) == 0:
            continue
        models[label] = {
            "rain_72h_mm": round(float(np.sum(p_arr)), 1),
            "peak_wind_mph": round(float(np.max(w_arr)), 1) if len(w_arr) else 0.0,
            "min_temp_c": round(float(np.nanmin(t_arr)), 1) if np.any(np.isfinite(t_arr)) else 0.0,
        }

    if not models:
        raise RuntimeError("Open-Meteo multi-model response contained no model series.")

    rains = [v["rain_72h_mm"] for v in models.values()]
    winds = [v["peak_wind_mph"] for v in models.values()]
    temps = [v["min_temp_c"] for v in models.values()]
    rain_range = round(max(rains) - min(rains), 1)
    wind_range = round(max(winds) - min(winds), 1)
    temp_range = round(max(temps) - min(temps), 1)

    if rain_range >= 15.0 or wind_range >= 12.0 or temp_range >= 4.0:
        agreement = "DIVERGENT"
    elif rain_range >= 6.0 or wind_range >= 6.0 or temp_range >= 2.0:
        agreement = "MODERATE"
    else:
        agreement = "HIGH"

    return {
        "source": "Open-Meteo Multi-Model API (ECMWF IFS · NOAA GFS · DWD ICON)",
        "horizon_hours": forecast_days * 24,
        "models": models,
        "spread": {
            "rain_72h_range_mm": rain_range,
            "peak_wind_range_mph": wind_range,
            "min_temp_range_c": temp_range,
        },
        "agreement": agreement,
    }
