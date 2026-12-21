"""Unit tests for ML Data Validation & Walk-Forward Forecast Post-Processing."""

from __future__ import annotations

import numpy as np

from src.feeds import build_offline_demo_feed
from src.ml_validator import (
    evaluate_walk_forward_ml_postprocessing,
    validate_weather_feed_ml,
)


def test_clean_feed_passes_ml_qc() -> None:
    feed, ea = build_offline_demo_feed("wet_winter_front")
    n = len(feed.precip_mm_h)
    hours = np.arange(n, dtype=np.float64)
    # Give realistic diurnal temperature & gust variability across warm-up + forecast
    feed.temp_c = 8.0 + 3.0 * np.sin(2.0 * np.pi * hours / 24.0)
    feed.wind_gust_mph = 16.0 + 4.0 * np.cos(2.0 * np.pi * hours / 18.0)
    report = validate_weather_feed_ml(feed, ea)
    assert report.qc_status == "PASS"
    assert report.physical_flags == []
    assert report.warmup_hours == feed.forecast_start_idx
    assert report.forecast_hours == len(feed.precip_mm_h) - feed.forecast_start_idx


def test_out_of_bounds_sensor_spike_triggers_fail() -> None:
    feed, ea = build_offline_demo_feed("dry_summer_storm")
    feed.precip_mm_h = feed.precip_mm_h.copy()
    feed.precip_mm_h[feed.forecast_start_idx + 5] = 250.0  # impossible UK hourly rain
    report = validate_weather_feed_ml(feed, ea)
    assert report.qc_status == "FAIL"
    assert "precip_out_of_uk_bounds" in report.physical_flags


def test_stuck_temperature_sensor_flagged() -> None:
    feed, ea = build_offline_demo_feed("wet_winter_front")
    assert feed.temp_c is not None
    feed.temp_c = feed.temp_c.copy()
    feed.temp_c[feed.forecast_start_idx : feed.forecast_start_idx + 30] = 11.2
    report = validate_weather_feed_ml(feed, ea)
    assert "stuck_temperature_series" in report.physical_flags
    assert report.qc_status in {"REVIEW", "FAIL"}


def test_walk_forward_gradient_boosting_reduces_systematic_bias() -> None:
    rng = np.random.default_rng(7)
    n = 1200
    rain_24h = rng.gamma(shape=1.5, scale=4.0, size=n)
    wind_mph = rng.normal(loc=18.0, scale=6.0, size=n).clip(2.0, 60.0)
    temp_c = 10.0 + 6.0 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 1.5, n)

    # Physical baseline with systematic nonlinear bias under wet/windy regimes
    physical_pred = 1.2 + 0.18 * rain_24h + 0.02 * wind_mph
    true_bias = 0.06 * np.maximum(0.0, rain_24h - 8.0) - 0.04 * (temp_c - 10.0)
    observed = np.maximum(0.0, physical_pred + true_bias + rng.normal(0, 0.15, n))

    feats = np.column_stack([rain_24h, wind_mph, temp_c])
    res = evaluate_walk_forward_ml_postprocessing(
        features=feats,
        physical_pred=physical_pred,
        observed=observed,
        n_folds=4,
    )
    assert res.n_test_samples > 600
    assert res.calibrated_rmse < res.raw_rmse
    assert res.rmse_reduction_pct > 20.0
    assert res.calibrated_mae < res.raw_mae


def test_implausible_temp_jump_classified_as_data_glitch() -> None:
    feed, ea = build_offline_demo_feed("wet_winter_front")
    n = len(feed.precip_mm_h)
    hours = np.arange(n, dtype=np.float64)
    feed.temp_c = 10.0 + 2.5 * np.sin(2.0 * np.pi * hours / 24.0)
    feed.wind_gust_mph = 15.0 + 3.0 * np.cos(2.0 * np.pi * hours / 18.0)
    # Inject physically implausible 18C 1-hour sensor glitch
    feed.temp_c[feed.forecast_start_idx + 12] = -8.0
    report = validate_weather_feed_ml(feed, ea)
    assert report.data_glitch_count >= 1
    assert report.qc_status in {"REVIEW", "FAIL"}

