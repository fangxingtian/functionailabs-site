"""ML Data Validation, Anomaly Detection & Walk-Forward Forecast Post-Processing.

Two production-grade meteorological QC & calibration components built with
scikit-learn + NumPy under strict issue-time (no-lookahead) discipline:

1. `validate_weather_feed_ml`:
   - Layer 1: Physical sanity & sensor-health checks (NaNs, physical bounds,
     stuck-sensor flatlines, UK EA gauge freshness).
   - Layer 2: Causal multivariate `IsolationForest` fitted strictly on the
     14-day warm-up window to score joint forecast anomalies (precip, wind
     gusts, temperature, PET, and 1-hour step changes) without future leakage.

2. `evaluate_walk_forward_ml_postprocessing`:
   - Strict chronological walk-forward validation using
     `HistGradientBoostingRegressor` to calibrate physical-model residuals
     against held-out observations without lookahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler

from src.feeds import EARiverStatus, HourlyWeatherFeed


@dataclass
class MLValidationReport:
    """Structured ML & physical quality-control report for a live weather feed."""

    qc_status: str  # PASS | REVIEW | FAIL
    model_name: str
    warmup_hours: int
    forecast_hours: int
    physical_flags: list[str] = field(default_factory=list)
    ea_gauge_fresh: bool | None = None
    ea_gauge_age_hours: float | None = None
    ml_anomaly_count: int = 0
    ml_anomaly_rate_pct: float = 0.0
    physical_extreme_count: int = 0
    data_glitch_count: int = 0
    worst_anomaly_score: float = 0.0
    flagged_timestamps_utc: list[str] = field(default_factory=list)
    anomaly_classifications: list[dict[str, Any]] = field(default_factory=list)
    drift_zscores: dict[str, float] = field(default_factory=dict)
    summary: str = ""


@dataclass
class WalkForwardPostProcessingResult:
    """Out-of-sample walk-forward evaluation for ML residual post-processing."""

    model_name: str
    n_folds: int
    n_test_samples: int
    raw_rmse: float
    calibrated_rmse: float
    rmse_reduction_pct: float
    raw_mae: float
    calibrated_mae: float
    mae_reduction_pct: float


def _build_multivariate_features(feed: HourlyWeatherFeed) -> np.ndarray:
    """Build causal hourly feature matrix [precip, d_precip, pet, temp, d_temp, wind, d_wind]."""
    n = len(feed.precip_mm_h)
    precip = np.asarray(feed.precip_mm_h, dtype=np.float64)
    pet = np.asarray(feed.pet_mm_h, dtype=np.float64)
    temp = (
        np.asarray(feed.temp_c, dtype=np.float64)
        if feed.temp_c is not None
        else np.full(n, 10.0, dtype=np.float64)
    )
    wind = (
        np.asarray(feed.wind_gust_mph, dtype=np.float64)
        if feed.wind_gust_mph is not None
        else np.full(n, 15.0, dtype=np.float64)
    )

    d_precip = np.diff(precip, prepend=precip[0])
    d_temp = np.diff(temp, prepend=temp[0])
    d_wind = np.diff(wind, prepend=wind[0])

    return np.column_stack([precip, d_precip, pet, temp, d_temp, wind, d_wind])


def _has_stuck_flatline(arr: np.ndarray, min_run: int = 18) -> bool:
    """Detect suspicious constant non-zero sensor flatlines over >= min_run hours."""
    if len(arr) < min_run:
        return False
    diffs = np.abs(np.diff(arr))
    run = 1
    for i, d in enumerate(diffs):
        if d < 1e-6 and abs(arr[i + 1]) > 1e-6:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 1
    return False


def validate_weather_feed_ml(
    feed: HourlyWeatherFeed,
    ea: EARiverStatus | None = None,
    contamination: float = 0.03,
    random_state: int = 42,
) -> MLValidationReport:
    """Run physical sanity checks + causal IsolationForest QC on a weather feed."""
    precip = np.asarray(feed.precip_mm_h, dtype=np.float64)
    pet = np.asarray(feed.pet_mm_h, dtype=np.float64)
    temp = (
        np.asarray(feed.temp_c, dtype=np.float64)
        if feed.temp_c is not None
        else None
    )
    wind = (
        np.asarray(feed.wind_gust_mph, dtype=np.float64)
        if feed.wind_gust_mph is not None
        else None
    )

    physical_flags: list[str] = []

    if not (np.all(np.isfinite(precip)) and np.all(np.isfinite(pet))):
        physical_flags.append("non_finite_precip_or_pet")
    if np.any(precip < -1e-6) or np.any(precip > 120.0):
        physical_flags.append("precip_out_of_uk_bounds")
    if temp is not None:
        if not np.all(np.isfinite(temp)):
            physical_flags.append("non_finite_temperature")
        elif np.any(temp < -30.0) or np.any(temp > 45.0):
            physical_flags.append("temp_out_of_uk_bounds")
        if _has_stuck_flatline(temp, min_run=24):
            physical_flags.append("stuck_temperature_series")
    if wind is not None:
        if not np.all(np.isfinite(wind)):
            physical_flags.append("non_finite_wind_gust")
        elif np.any(wind < -1e-6) or np.any(wind > 130.0):
            physical_flags.append("wind_gust_out_of_uk_bounds")
        if _has_stuck_flatline(wind, min_run=24):
            physical_flags.append("stuck_wind_series")

    # UK EA gauge freshness check
    ea_fresh: bool | None = None
    ea_age_h: float | None = None
    if ea is not None and ea.latest_reading_utc:
        try:
            reading_dt = datetime.fromisoformat(
                ea.latest_reading_utc.replace("Z", "+00:00")
            )
            now_dt = datetime.fromisoformat(feed.fetched_utc.replace("Z", "+00:00"))
            ea_age_h = round(max(0.0, (now_dt - reading_dt).total_seconds() / 3600.0), 2)
            ea_fresh = ea_age_h <= 24.0
            if not ea_fresh:
                physical_flags.append(f"stale_ea_gauge_{ea_age_h:.1f}h")
        except Exception:
            ea_fresh = None

    split = max(24, min(int(feed.forecast_start_idx), len(precip) - 1))
    warmup_hours = split
    forecast_hours = max(0, len(precip) - split)

    if physical_flags and any(f.startswith("non_finite") for f in physical_flags):
        return MLValidationReport(
            qc_status="FAIL",
            model_name="IsolationForest (causal 14d warm-up)",
            warmup_hours=warmup_hours,
            forecast_hours=forecast_hours,
            physical_flags=physical_flags,
            ea_gauge_fresh=ea_fresh,
            ea_gauge_age_hours=ea_age_h,
            summary="Hard physical QC failure: non-finite values detected in feed.",
        )

    # Causal feature scaling + IsolationForest fitted strictly on warm-up history
    feats = _build_multivariate_features(feed)
    x_train = feats[:split]
    x_fcst = feats[split:]

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_fcst_s = scaler.transform(x_fcst) if len(x_fcst) > 0 else np.empty((0, feats.shape[1]))

    # Drift z-scores (forecast mean vs warm-up distribution)
    drift_zscores: dict[str, float] = {}
    if len(x_fcst) > 0:
        for idx, name in [(0, "precip"), (3, "temp"), (5, "wind_gust")]:
            mu = float(np.mean(x_train[:, idx]))
            sd = float(np.std(x_train[:, idx]))
            z = (float(np.mean(x_fcst[:, idx])) - mu) / max(sd, 1e-3)
            drift_zscores[name] = round(z, 2)

    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
    )
    iso.fit(x_train_s)

    physical_extreme_count = 0
    data_glitch_count = 0
    anomaly_classifications: list[dict[str, Any]] = []

    if len(x_fcst_s) > 0:
        preds = iso.predict(x_fcst_s)  # -1 = anomaly, 1 = normal
        scores = iso.decision_function(x_fcst_s)
        anom_idx = np.where(preds == -1)[0]
        anom_count = int(len(anom_idx))
        anom_rate = round(100.0 * anom_count / len(x_fcst_s), 1)
        worst_score = round(float(np.min(scores)), 4)
        flagged_ts = [feed.timestamps_utc[split + int(i)] for i in anom_idx[:10]]

        # Separate coherent PHYSICAL_EXTREME (keep for trading/risk) vs DATA_GLITCH (quarantine)
        for idx in anom_idx:
            row = x_fcst[int(idx)]
            p_val, dp_val, _, t_val, dt_val, w_val, dw_val = row
            is_glitch = (
                abs(dt_val) > 10.0
                or abs(dw_val) > 45.0
                or p_val < 0.0
                or p_val > 120.0
                or w_val < 0.0
                or w_val > 130.0
            )
            label = "DATA_GLITCH" if is_glitch else "PHYSICAL_EXTREME"
            if is_glitch:
                data_glitch_count += 1
            else:
                physical_extreme_count += 1
            if len(anomaly_classifications) < 10:
                anomaly_classifications.append(
                    {
                        "timestamp_utc": feed.timestamps_utc[split + int(idx)],
                        "category": label,
                        "score": round(float(scores[int(idx)]), 4),
                        "precip_mm_h": round(float(p_val), 2),
                        "wind_gust_mph": round(float(w_val), 1),
                        "temp_c": round(float(t_val), 1),
                    }
                )
    else:
        anom_count = 0
        anom_rate = 0.0
        worst_score = 0.0
        flagged_ts = []

    if any(
        f in {"precip_out_of_uk_bounds", "temp_out_of_uk_bounds", "wind_gust_out_of_uk_bounds"}
        for f in physical_flags
    ) or data_glitch_count > 0:
        qc_status = "FAIL" if any(f.endswith("_out_of_uk_bounds") for f in physical_flags) else "REVIEW"
    elif physical_flags or anom_rate > 15.0:
        qc_status = "REVIEW"
    else:
        qc_status = "PASS"

    summary = (
        f"QC {qc_status}: {len(physical_flags)} physical flag(s); "
        f"IsolationForest flagged {anom_count}/{forecast_hours}h "
        f"({physical_extreme_count} physical extreme, {data_glitch_count} data glitch)."
    )

    return MLValidationReport(
        qc_status=qc_status,
        model_name="IsolationForest (causal 14d warm-up)",
        warmup_hours=warmup_hours,
        forecast_hours=forecast_hours,
        physical_flags=physical_flags,
        ea_gauge_fresh=ea_fresh,
        ea_gauge_age_hours=ea_age_h,
        ml_anomaly_count=anom_count,
        ml_anomaly_rate_pct=anom_rate,
        physical_extreme_count=physical_extreme_count,
        data_glitch_count=data_glitch_count,
        worst_anomaly_score=worst_score,
        flagged_timestamps_utc=flagged_ts,
        anomaly_classifications=anomaly_classifications,
        drift_zscores=drift_zscores,
        summary=summary,
    )


def evaluate_walk_forward_ml_postprocessing(
    features: np.ndarray,
    physical_pred: np.ndarray,
    observed: np.ndarray,
    n_folds: int = 4,
    random_state: int = 42,
) -> WalkForwardPostProcessingResult:
    """Expanding-window walk-forward HistGradientBoosting residual calibration.

    Trains strictly on past indices [0 : fold_start] to predict residuals
    (observed - physical_pred) on future indices [fold_start : fold_end].
    """
    x = np.asarray(features, dtype=np.float64)
    p = np.asarray(physical_pred, dtype=np.float64)
    y = np.asarray(observed, dtype=np.float64)
    n = len(y)
    if n < 200:
        raise ValueError("Need at least 200 samples for walk-forward evaluation.")

    # Reserve first 40% as minimum initial training window; split remaining 60% into n_folds
    start = int(0.4 * n)
    fold_size = (n - start) // n_folds

    raw_errors: list[np.ndarray] = []
    cal_errors: list[np.ndarray] = []

    for k in range(n_folds):
        t0 = start + k * fold_size
        t1 = n if k == n_folds - 1 else t0 + fold_size
        if t1 <= t0:
            continue

        x_tr = np.column_stack([x[:t0], p[:t0]])
        resid_tr = y[:t0] - p[:t0]
        x_te = np.column_stack([x[t0:t1], p[t0:t1]])

        model = HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.05,
            max_iter=120,
            min_samples_leaf=20,
            random_state=random_state + k,
        )
        model.fit(x_tr, resid_tr)
        pred_resid = model.predict(x_te)
        y_cal = np.maximum(0.0, p[t0:t1] + pred_resid)

        raw_errors.append(y[t0:t1] - p[t0:t1])
        cal_errors.append(y[t0:t1] - y_cal)

    all_raw = np.concatenate(raw_errors)
    all_cal = np.concatenate(cal_errors)

    raw_rmse = float(np.sqrt(np.mean(all_raw ** 2)))
    cal_rmse = float(np.sqrt(np.mean(all_cal ** 2)))
    raw_mae = float(np.mean(np.abs(all_raw)))
    cal_mae = float(np.mean(np.abs(all_cal)))

    rmse_red = 100.0 * (raw_rmse - cal_rmse) / max(raw_rmse, 1e-9)
    mae_red = 100.0 * (raw_mae - cal_mae) / max(raw_mae, 1e-9)

    return WalkForwardPostProcessingResult(
        model_name="HistGradientBoostingRegressor (walk-forward residual calibration)",
        n_folds=n_folds,
        n_test_samples=int(len(all_raw)),
        raw_rmse=round(raw_rmse, 4),
        calibrated_rmse=round(cal_rmse, 4),
        rmse_reduction_pct=round(rmse_red, 2),
        raw_mae=round(raw_mae, 4),
        calibrated_mae=round(cal_mae, 4),
        mae_reduction_pct=round(mae_red, 2),
    )
