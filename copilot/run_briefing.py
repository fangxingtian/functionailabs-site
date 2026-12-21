#!/usr/bin/env python3
"""CLI entry point for FunctionMet Flood & Rain Action Copilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from src.briefing import render_html_briefing, render_markdown_briefing
from src.feeds import (
    EARiverStatus,
    build_offline_demo_feed,
    build_offline_multimodel_spread,
    fetch_multimodel_spread,
    fetch_open_meteo_hourly,
    fetch_uk_ea_river_status,
)
from src.ml_validator import validate_weather_feed_ml
from src.risk_engine import evaluate_copilot, load_site_config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run FunctionMet Flood & Rain Action Copilot and generate 05:30 AM briefing."
    )
    parser.add_argument(
        "--config",
        default="config/sites.json",
        help="Path to site/catchment JSON configuration.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Directory to save Markdown & HTML briefing outputs.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic offline Oxfordshire demo fixture instead of live APIs.",
    )
    parser.add_argument(
        "--demo-scenario",
        choices=["wet_winter_front", "dry_summer_storm"],
        default="wet_winter_front",
        help="Offline demo scenario (used with --offline or on network fallback).",
    )
    parser.add_argument(
        "--prefix",
        default="functionmet_dawn_briefing",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to write live_status.json for Cloudflare Pages frontend.",
    )
    parser.add_argument(
        "--archive-dir",
        default=None,
        help="Optional directory to append immutable daily YYYY-MM-DD.json issue-time snapshots.",
    )
    args = parser.parse_args()

    cfg = load_site_config(args.config)
    catch = cfg["catchment"]
    lat = float(catch["lat"])
    lon = float(catch["lon"])
    preferred_river = str(catch.get("preferred_ea_river", "Ock"))

    if args.offline:
        feed, ea = build_offline_demo_feed(args.demo_scenario, lat=lat, lon=lon)
        mm_spread = build_offline_multimodel_spread()
    else:
        try:
            feed = fetch_open_meteo_hourly(lat=lat, lon=lon, past_days=14, forecast_days=3)
            try:
                ea = fetch_uk_ea_river_status(
                    lat=lat, lon=lon, preferred_river=preferred_river
                )
            except Exception as ea_err:
                ea = EARiverStatus(
                    source="UK EA API (Unavailable)",
                    station_label="Unavailable",
                    river_name=preferred_river,
                    latest_level_m=None,
                    latest_reading_utc=None,
                    active_warnings=[],
                    note=f"EA fetch skipped: {ea_err}",
                )
            try:
                mm_spread = fetch_multimodel_spread(lat=lat, lon=lon, forecast_days=3)
            except Exception as mm_err:
                mm_spread = build_offline_multimodel_spread()
                mm_spread["source"] = f"Fallback ({mm_err})"
        except Exception as err:
            print(
                f"[warn] Live Open-Meteo fetch failed ({err}); falling back to offline fixture '{args.demo_scenario}'.",
                file=sys.stderr,
            )
            feed, ea = build_offline_demo_feed(args.demo_scenario, lat=lat, lon=lon)
            mm_spread = build_offline_multimodel_spread()

    summary = evaluate_copilot(feed, ea, cfg)
    ml_report = validate_weather_feed_ml(feed, ea)
    md_text = render_markdown_briefing(summary)
    html_text = render_html_briefing(summary)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{args.prefix}.md"
    html_path = out_dir / f"{args.prefix}.html"
    md_path.write_text(md_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")

    if args.export_json:
        json_path = Path(args.export_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(summary)
        payload["ml_validation"] = asdict(ml_report)
        payload["multimodel_spread"] = mm_spread
        json_path.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(f"JSON Export:          {json_path.resolve()}")

    if args.archive_dir:
        arch_dir = Path(args.archive_dir)
        arch_dir.mkdir(parents=True, exist_ok=True)
        day_tag = summary.fetched_utc[:10]
        snap_path = arch_dir / f"{day_tag}.json"
        snap = {
            "issue_utc": summary.fetched_utc,
            "overall_status": summary.overall_status,
            "baseline_peak_m3_s": summary.baseline_peak_m3_s,
            "k4_min_peak_m3_s": summary.k4_min_peak_m3_s,
            "k4_max_peak_m3_s": summary.k4_max_peak_m3_s,
            "hazards": summary.hazards,
            "ml_validation": asdict(ml_report),
            "multimodel_spread": mm_spread,
        }
        snap_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        print(f"Snapshot Archive:     {snap_path.resolve()}")

    print(f"ML Feed Validation:   {ml_report.summary}")

    print(f"Overall Status:       {summary.overall_status}")
    print(f"Feed Source:          {summary.feed_source}")
    print(f"Antecedent Soil Fill: {summary.antecedent_soil_fill_pct:.0f}%")
    print(
        f"GR4H Peak Discharge:  {summary.baseline_peak_m3_s:.2f} m3/s "
        f"(K4 band {summary.k4_min_peak_m3_s:.2f}-{summary.k4_max_peak_m3_s:.2f})"
    )
    print(f"False Alarms Cut:     {summary.false_alarms_suppressed_count}/{len(summary.site_assessments)}")
    print(f"Markdown Briefing:    {md_path.resolve()}")
    print(f"HTML Briefing:        {html_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
