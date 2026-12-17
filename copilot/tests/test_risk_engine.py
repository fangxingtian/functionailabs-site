"""Tests for K4 uncertainty engine and false-alarm suppression logic."""

from pathlib import Path

from src.feeds import build_offline_demo_feed
from src.risk_engine import evaluate_copilot, load_site_config


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "sites.json"


def test_wet_winter_triggers_alerts_and_k4_band_ordered():
    cfg = load_site_config(CONFIG_PATH)
    feed, ea = build_offline_demo_feed("wet_winter_front")
    summary = evaluate_copilot(feed, ea, cfg)

    assert summary.overall_status == "RED"
    assert summary.hazards["flood_rain"]["status"] == "RED"
    assert summary.hazards["wind_gust"]["status"] == "RED"
    assert summary.hazards["frost_ice"]["status"] == "RED"
    assert summary.hazards["wind_gust"]["peak_mph"] >= 45.0
    assert summary.hazards["frost_ice"]["min_temp_c"] <= 0.0
    assert summary.scenario_peaks_m3_s["rain_x08"] < summary.baseline_peak_m3_s
    assert summary.scenario_peaks_m3_s["rain_x12"] > summary.baseline_peak_m3_s
    assert summary.antecedent_soil_fill_pct > 70.0


def test_dry_summer_suppresses_false_alarms_for_identical_rain():
    cfg = load_site_config(CONFIG_PATH)
    wet_feed, wet_ea = build_offline_demo_feed("wet_winter_front")
    dry_feed, dry_ea = build_offline_demo_feed("dry_summer_storm")

    wet_summary = evaluate_copilot(wet_feed, wet_ea, cfg)
    dry_summary = evaluate_copilot(dry_feed, dry_ea, cfg)

    # Identical 32 mm forecast rainfall in both scenarios
    assert abs(wet_summary.forecast_max_24h_rain_mm - dry_summary.forecast_max_24h_rain_mm) < 1e-6
    assert dry_summary.baseline_peak_m3_s < 0.4 * wet_summary.baseline_peak_m3_s
    assert dry_summary.overall_status == "GREEN"
    assert dry_summary.false_alarms_suppressed_count == 3
