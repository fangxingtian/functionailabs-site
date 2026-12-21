# FunctionAI Labs & FunctionMet — Live UK Weather Decision Board

**Live Site:** https://functionailabs.com/functionmet/  
**Live UK Operations Board:** https://functionailabs.com/functionmet/live-demo

This repository hosts the **FunctionAI Labs / FunctionMet** website (`site/`) alongside the zero-R-dependency **FunctionMet Multi-Hazard Operations Engine** (`copilot/`), automatically refreshed every morning at **05:30 UTC** via GitHub Actions and deployed to Cloudflare Pages.

## Key Engineering & Scientific Highlights
- **Pure-Python / NumPy GR4H Hydrological Engine (`copilot/src/gr4h.py`):**
  - Calibrated on **River Ock at Abingdon (`NRFA 39081`, 233.6 km²)** using CAMELS-GB v2 hourly data (`1999–2015`, 149,016 hours).
  - Verified to **exact 6-decimal parity (`Δ = 0.000000`)** against the frozen `R/airGR` K3 release on the `2010–2015` independent holdout (`51,863` eligible hours): **`KGE 0.953761`**, **`NSE 0.912462`**, **`RMSE 0.559216 m³/s`**, **`Volume Bias +1.5278%`**.
  - Executes 17 years of hourly simulation in `~2.5 s` (single 72h forecast in `< 5 ms`).
- **6-Year False-Alarm Backtest (`2010–2015`, 2,153 Daily 06:00 UTC Cycles):**
  - Compared against a naive `>= 20 mm / 24h` raw rainfall rule, soil-aware GR4H reduced false alarms by **`32%–62%`** across UK Construction, Logistics, and Property thresholds while raising CSI from `0.02–0.07` to `0.68–0.73`.
- **Live UK Multi-Hazard Scoring (`copilot/src/feeds.py`, `copilot/src/risk_engine.py`):**
  - Free live **Open-Meteo** hourly forecasts (rain, ET0, 10m wind gusts in mph, 2m temperature in °C) + **UK Environment Agency** live Abingdon river gauge & flood warnings.
  - Evaluates **Flood & Rain (GR4H + K4 ±20% / ±3h uncertainty band)**, **Wind Gust (crane/working-at-height limits)**, and **Frost & Ice (overnight gritting/route ice)**.
- **ML Data Validation & Walk-Forward Post-Processing (`copilot/src/ml_validator.py`, `copilot/scripts/benchmark_ml_and_crps.py`):**
  - Layer 1 physical sanity & sensor-health QC (UK meteorological bounds, stuck-sensor flatline detection, UK EA gauge freshness) + **Physical Extreme vs. Data Glitch** separation (`PHYSICAL_EXTREME` vs `DATA_GLITCH`).
  - Layer 2 causal multivariate `IsolationForest` (`scikit-learn`) fitted strictly on the 14-day warm-up baseline to flag anomalous forecast hours and track NWP-to-baseline drift z-scores.
  - **Real 17-Year River Ock Walk-Forward Benchmark (`2010–2015`, 51,863 held-out hours, zero lookahead):** Expanding-window `HistGradientBoostingRegressor` residual calibration reduced holdout RMSE from **`0.5592 → 0.4818 m³/s` (`-13.85%`)**, MAE by **`-21.61%`**, NSE **`0.9125 → 0.9350`**, and high-flow tail (`≥ 5.5 m³/s`) RMSE by **`-9.38%`** (with honest neutral performance `-0.33%` during the out-of-distribution 2014 UK winter floods).
  - **Probabilistic Proper Scoring (`2,143` daily cycles × 25 full physical GR4H integrations = 53,575 runs):** Ensemble Peak CRPS **`0.3796 m³/s`** vs deterministic Peak MAE `0.4092 m³/s` (**`+7.2%` CRPS skill**); Amber (`5.5 m³/s`) Brier Skill Score **`0.6835`**.
- **Multi-Model NWP Spread & Zero-Lookahead Archive (`copilot/src/feeds.py`, `site/functionmet/data/archive/`):**
  - Parallel 72h multi-model comparison across **ECMWF IFS**, **NOAA GFS**, and **DWD ICON** (rain, wind gusts, min temperature spread & consensus agreement), plus immutable daily `05:30 UTC` issue-time snapshot archiving.
- **Zero-Cost Automated Publishing (`.github/workflows/daily-functionmet-deploy.yml`):**
  - Runs daily at **05:30 UTC**, runs unit tests, updates `site/functionmet/data/live_status.json`, and deploys `site/` to Cloudflare Pages via Wrangler.

## Quickstart (Local)
```bash
cd copilot
python3 run_briefing.py --config config/sites.json --export-json ../site/functionmet/data/live_status.json
```

## Scientific Scope
Outputs provide catchment-scale runoff and operational threshold decision support and do not replace official UK Environment Agency statutory flood warnings or 2D inundation depth mapping.
