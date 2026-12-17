"""K4-derived 5-scenario uncertainty engine & site operational threshold scorer.

Runs the pure-Python GR4H hydrological model over:
  1. Warm-up period (past 14 days) -> exact rolling antecedent soil state (S, R, UH1, UH2)
  2. 72-hour forecast window under 5 K4 perturbation scenarios:
     - baseline
     - rain_x08 (0.8x rainfall)
     - rain_x12 (1.2x rainfall)
     - timing_minus3h (-3h shift, total volume preserved)
     - timing_plus3h (+3h shift, total volume preserved)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.feeds import EARiverStatus, HourlyWeatherFeed
from src.gr4h import GR4HParams, GR4HResult, create_initial_state, run_gr4h


@dataclass
class SiteAssessment:
    site_id: str
    site_name: str
    vertical: str
    status: str  # GREEN | AMBER | RED (worst across Flood, Wind, Frost)
    flood_status: str
    wind_status: str
    frost_status: str
    confidence: str  # HIGH | MEDIUM | LOW
    baseline_peak_m3_s: float
    k4_min_peak_m3_s: float
    k4_max_peak_m3_s: float
    peak_time_utc: str
    amber_threshold_m3_s: float
    red_threshold_m3_s: float
    peak_wind_gust_mph: float
    min_temp_c: float
    naive_rain_would_alert: bool
    false_alarm_suppressed: bool
    recommended_action: str
    notify_channel: str
    rationale: str


@dataclass
class CopilotRunSummary:
    catchment_name: str
    calibration_provenance: str
    feed_source: str
    fetched_utc: str
    forecast_start_utc: str
    forecast_end_utc: str
    warmup_days: int
    forecast_hours: int
    antecedent_soil_fill_pct: float
    antecedent_routing_fill_pct: float
    forecast_total_rain_mm: float
    forecast_max_24h_rain_mm: float
    baseline_peak_m3_s: float
    k4_min_peak_m3_s: float
    k4_max_peak_m3_s: float
    peak_time_utc: str
    scenario_peaks_m3_s: dict[str, float]
    ea_status: EARiverStatus
    site_assessments: list[SiteAssessment]
    overall_status: str
    false_alarms_suppressed_count: int
    hourly_forecast: list[dict[str, float | str]]
    hazards: dict[str, dict[str, Any]]


def load_site_config(config_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def _shift_series_preserve_volume(arr: np.ndarray, shift_hours: int) -> np.ndarray:
    """Shift a forecast precipitation pulse by +/- shift_hours without losing volume."""
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if shift_hours == 0:
        return arr.copy()
    if shift_hours > 0:
        out[shift_hours:] = arr[: n - shift_hours]
        out[-1] += float(arr[n - shift_hours :].sum())
    else:
        k = -shift_hours
        out[: n - k] = arr[k:]
        out[0] += float(arr[:k].sum())
    return out


def _max_rolling_sum(arr: np.ndarray, window: int) -> float:
    if len(arr) == 0:
        return 0.0
    w = min(window, len(arr))
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    return float(np.max(csum[w:] - csum[:-w]))


def _classify_level(peak: float, amber: float, red: float) -> str:
    if peak >= red:
        return "RED"
    if peak >= amber:
        return "AMBER"
    return "GREEN"


def _classify_frost(min_temp_c: float, amber_c: float, red_c: float) -> str:
    if min_temp_c <= red_c:
        return "RED"
    if min_temp_c <= amber_c:
        return "AMBER"
    return "GREEN"


def evaluate_copilot(
    feed: HourlyWeatherFeed,
    ea_status: EARiverStatus,
    config: dict[str, Any],
    params: GR4HParams | None = None,
    initial_prod_fill: float | None = None,
) -> CopilotRunSummary:
    """Run GR4H warm-up + 5 K4 forecast scenarios and score every site."""
    cfg_catch = config["catchment"]
    gr4h_params = params if params is not None else GR4HParams(
        area_km2=float(cfg_catch.get("area_km2", 233.5978125))
    )

    idx = feed.forecast_start_idx
    p_warm = feed.precip_mm_h[:idx]
    e_warm = feed.pet_mm_h[:idx]
    p_fcst = feed.precip_mm_h[idx:]
    e_fcst = feed.pet_mm_h[idx:]
    t_fcst = feed.timestamps_utc[idx:]

    # Choose sensible seasonal starting soil fill before the 14-day warm-up
    if initial_prod_fill is None:
        warm_rain = float(p_warm.sum())
        warm_pet = float(e_warm.sum())
        initial_prod_fill = 0.72 if warm_rain >= warm_pet else 0.32
    init_state = create_initial_state(
        gr4h_params,
        prod_fill=initial_prod_fill,
        rout_fill=0.45 if initial_prod_fill >= 0.5 else 0.18,
    )

    if len(p_warm) > 0:
        warm_res = run_gr4h(p_warm, e_warm, params=gr4h_params, initial_state=init_state)
        fcst_init = warm_res.final_state
    else:
        fcst_init = init_state

    soil_fill_pct = 100.0 * (fcst_init.prod_store / gr4h_params.x1)
    rout_fill_pct = 100.0 * (fcst_init.rout_store / gr4h_params.x3)

    # K4 5-scenario perturbation matrix
    scenario_inputs = {
        "baseline": p_fcst,
        "rain_x08": p_fcst * 0.8,
        "rain_x12": p_fcst * 1.2,
        "timing_minus3h": _shift_series_preserve_volume(p_fcst, -3),
        "timing_plus3h": _shift_series_preserve_volume(p_fcst, +3),
    }

    scenario_results: dict[str, GR4HResult] = {
        name: run_gr4h(p_s, e_fcst, params=gr4h_params, initial_state=fcst_init)
        for name, p_s in scenario_inputs.items()
    }
    scenario_peaks = {
        name: float(res.q_m3_s.max()) for name, res in scenario_results.items()
    }

    base_res = scenario_results["baseline"]
    base_peak_idx = int(np.argmax(base_res.q_m3_s))
    base_peak = float(base_res.q_m3_s[base_peak_idx])
    peak_time_utc = t_fcst[base_peak_idx] if t_fcst else feed.fetched_utc
    k4_min = min(scenario_peaks.values())
    k4_max = max(scenario_peaks.values())

    fcst_total_rain = float(p_fcst.sum())
    fcst_max_24h_rain = _max_rolling_sum(p_fcst, 24)

    # Wind Gust & Frost/Ice forecast arrays (graceful fallback if omitted)
    w_fcst = (
        feed.wind_gust_mph[idx:]
        if feed.wind_gust_mph is not None and len(feed.wind_gust_mph) >= len(feed.precip_mm_h)
        else np.zeros(len(p_fcst), dtype=np.float64)
    )
    temp_fcst = (
        feed.temp_c[idx:]
        if feed.temp_c is not None and len(feed.temp_c) >= len(feed.precip_mm_h)
        else np.full(len(p_fcst), 10.0, dtype=np.float64)
    )

    peak_wind_idx = int(np.argmax(w_fcst)) if len(w_fcst) else 0
    peak_wind_mph = float(w_fcst[peak_wind_idx]) if len(w_fcst) else 0.0
    peak_wind_time = t_fcst[peak_wind_idx] if t_fcst else feed.fetched_utc

    min_temp_idx = int(np.argmin(temp_fcst)) if len(temp_fcst) else 0
    min_temp_c = float(temp_fcst[min_temp_idx]) if len(temp_fcst) else 10.0
    min_temp_time = t_fcst[min_temp_idx] if t_fcst else feed.fetched_utc

    h_def = config.get("hazard_defaults", {})
    def_wind_amb = float(h_def.get("wind_amber_mph", 35.0))
    def_wind_red = float(h_def.get("wind_red_mph", 45.0))
    def_frost_amb = float(h_def.get("frost_amber_c", 2.0))
    def_frost_red = float(h_def.get("frost_red_c", 0.0))

    assessments: list[SiteAssessment] = []
    severity_rank = {"GREEN": 0, "AMBER": 1, "RED": 2}

    for site in config["sites"]:
        amber_t = float(site["amber_m3_s"])
        red_t = float(site["red_m3_s"])
        naive_t = float(site["naive_rain_alert_24h_mm"])
        w_amb = float(site.get("wind_amber_mph", def_wind_amb))
        w_red = float(site.get("wind_red_mph", def_wind_red))
        f_amb = float(site.get("frost_amber_c", def_frost_amb))
        f_red = float(site.get("frost_red_c", def_frost_red))

        base_lvl = _classify_level(base_peak, amber_t, red_t)
        min_lvl = _classify_level(k4_min, amber_t, red_t)
        max_lvl = _classify_level(k4_max, amber_t, red_t)

        # 1. Flood/Rain status & confidence
        if base_lvl == "RED":
            flood_status = "RED"
            confidence = "HIGH" if min_lvl == "RED" else "MEDIUM"
            flood_action = site["red_action"]
            rationale = (
                f"Flood: peak {base_peak:.2f} m³/s exceeds RED ({red_t:.1f} m³/s) at {soil_fill_pct:.0f}% soil fill."
            )
        elif base_lvl == "AMBER":
            flood_status = "AMBER"
            confidence = "HIGH" if min_lvl in ("AMBER", "RED") else "MEDIUM"
            flood_action = site["amber_action"]
            rationale = (
                f"Flood: peak {base_peak:.2f} m³/s crosses AMBER ({amber_t:.1f} m³/s); K4 upper {k4_max:.2f} m³/s."
            )
        elif max_lvl in ("AMBER", "RED"):
            flood_status = "AMBER"
            confidence = "LOW"
            flood_action = site["amber_action"]
            rationale = (
                f"Flood: baseline GREEN ({base_peak:.2f}), K4 +20% reaches {k4_max:.2f} m³/s (Watch)."
            )
        else:
            flood_status = "GREEN"
            confidence = "HIGH"
            flood_action = ""
            rationale = (
                f"Flood: clear ({k4_max:.2f} < {amber_t:.1f} m³/s at {soil_fill_pct:.0f}% soil)."
            )

        naive_alert = fcst_max_24h_rain >= naive_t
        suppressed = naive_alert and (flood_status == "GREEN")
        if suppressed:
            rationale += (
                f" Raw rain app would alert ({fcst_max_24h_rain:.1f} >= {naive_t:.0f} mm), suppressed by dry soil."
            )

        # 2. Wind Gust status
        wind_status = _classify_level(peak_wind_mph, w_amb, w_red)
        wind_action = ""
        if wind_status == "RED":
            wind_action = site.get("wind_red_action", "Suspend wind-sensitive operations during peak gusts.")
            rationale += f" Wind: RED ({peak_wind_mph:.0f} >= {w_red:.0f} mph)."
        elif wind_status == "AMBER":
            wind_action = site.get("wind_amber_action", "Monitor gust windows for high-sided vehicles/cranes.")
            rationale += f" Wind: AMBER ({peak_wind_mph:.0f} >= {w_amb:.0f} mph)."

        # 3. Frost & Ice status
        frost_status = _classify_frost(min_temp_c, f_amb, f_red)
        frost_action = ""
        if frost_status == "RED":
            frost_action = site.get("frost_red_action", "Dispatch gritting crew before 05:30 and check freeze protection.")
            rationale += f" Frost: RED (min {min_temp_c:.1f}°C <= {f_red:.1f}°C)."
        elif frost_status == "AMBER":
            frost_action = site.get("frost_amber_action", "Put gritting/ice watch on standby for dawn shifts.")
            rationale += f" Frost: AMBER (min {min_temp_c:.1f}°C <= {f_amb:.1f}°C)."

        site_status = max(
            [flood_status, wind_status, frost_status], key=lambda lv: severity_rank[lv]
        )
        actions = [a for a in (flood_action, wind_action, frost_action) if a]
        recommended_action = " ".join(actions) if actions else site["green_action"]

        assessments.append(
            SiteAssessment(
                site_id=site["id"],
                site_name=site["name"],
                vertical=site["vertical"],
                status=site_status,
                flood_status=flood_status,
                wind_status=wind_status,
                frost_status=frost_status,
                confidence=confidence,
                baseline_peak_m3_s=base_peak,
                k4_min_peak_m3_s=k4_min,
                k4_max_peak_m3_s=k4_max,
                peak_time_utc=peak_time_utc,
                amber_threshold_m3_s=amber_t,
                red_threshold_m3_s=red_t,
                peak_wind_gust_mph=round(peak_wind_mph, 1),
                min_temp_c=round(min_temp_c, 1),
                naive_rain_would_alert=naive_alert,
                false_alarm_suppressed=suppressed,
                recommended_action=recommended_action,
                notify_channel=site["notify_channel"],
                rationale=rationale,
            )
        )

    overall_status = max(assessments, key=lambda a: severity_rank[a.status]).status
    flood_overall = max(assessments, key=lambda a: severity_rank[a.flood_status]).flood_status
    wind_overall = max(assessments, key=lambda a: severity_rank[a.wind_status]).wind_status
    frost_overall = max(assessments, key=lambda a: severity_rank[a.frost_status]).frost_status
    suppressed_count = sum(1 for a in assessments if a.false_alarm_suppressed)

    all_q = np.vstack([res.q_m3_s for res in scenario_results.values()])
    q_min_series = np.min(all_q, axis=0)
    q_max_series = np.max(all_q, axis=0)
    hourly_forecast = [
        {
            "time_utc": t_fcst[i] if i < len(t_fcst) else "",
            "rain_mm": round(float(p_fcst[i]), 2),
            "baseline_m3_s": round(float(base_res.q_m3_s[i]), 3),
            "k4_min_m3_s": round(float(q_min_series[i]), 3),
            "k4_max_m3_s": round(float(q_max_series[i]), 3),
            "wind_gust_mph": round(float(w_fcst[i]), 1),
            "temp_c": round(float(temp_fcst[i]), 1),
        }
        for i in range(len(p_fcst))
    ]

    hazards = {
        "flood_rain": {
            "status": flood_overall,
            "peak_m3_s": round(base_peak, 2),
            "k4_min_m3_s": round(k4_min, 2),
            "k4_max_m3_s": round(k4_max, 2),
            "peak_time_utc": peak_time_utc,
            "soil_fill_pct": round(soil_fill_pct, 1),
        },
        "wind_gust": {
            "status": wind_overall,
            "peak_mph": round(peak_wind_mph, 1),
            "peak_time_utc": peak_wind_time,
            "hours_above_amber": int(np.sum(w_fcst >= def_wind_amb)),
            "amber_mph": def_wind_amb,
            "red_mph": def_wind_red,
        },
        "frost_ice": {
            "status": frost_overall,
            "min_temp_c": round(min_temp_c, 1),
            "min_time_utc": min_temp_time,
            "frost_hours_below_0c": int(np.sum(temp_fcst <= 0.0)),
            "amber_c": def_frost_amb,
            "red_c": def_frost_red,
        },
    }

    return CopilotRunSummary(
        catchment_name=cfg_catch["name"],
        calibration_provenance=cfg_catch["calibration_provenance"],
        feed_source=feed.source,
        fetched_utc=feed.fetched_utc,
        forecast_start_utc=t_fcst[0] if t_fcst else feed.fetched_utc,
        forecast_end_utc=t_fcst[-1] if t_fcst else feed.fetched_utc,
        warmup_days=int(round(len(p_warm) / 24.0)),
        forecast_hours=len(p_fcst),
        antecedent_soil_fill_pct=soil_fill_pct,
        antecedent_routing_fill_pct=rout_fill_pct,
        forecast_total_rain_mm=fcst_total_rain,
        forecast_max_24h_rain_mm=fcst_max_24h_rain,
        baseline_peak_m3_s=base_peak,
        k4_min_peak_m3_s=k4_min,
        k4_max_peak_m3_s=k4_max,
        peak_time_utc=peak_time_utc,
        scenario_peaks_m3_s=scenario_peaks,
        ea_status=ea_status,
        site_assessments=assessments,
        overall_status=overall_status,
        false_alarms_suppressed_count=suppressed_count,
        hourly_forecast=hourly_forecast,
        hazards=hazards,
    )
