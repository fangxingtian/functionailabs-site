#!/usr/bin/env python3
"""Export precomputed 6-year River Ock (2010-2015) backtest matrix to JSON
for the zero-backend FunctionMet Cloudflare Pages interactive simulator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.gr4h import GR4HParams, create_initial_state, run_gr4h
from src.risk_engine import _max_rolling_sum
from tests.validate_ock_historical import compute_metrics, load_ock_dataset, score_contingency


FLOW_THRESHOLDS = [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0]
RAIN_THRESHOLDS = [15, 18, 20, 22, 25, 30]


def main() -> int:
    ds = load_ock_dataset()
    params = GR4HParams()
    init = create_initial_state(params, prod_fill=0.3, rout_fill=0.5)

    t0 = time.perf_counter()
    res = run_gr4h(ds["rain"], ds["pet"], params=params, initial_state=init)
    elapsed_s = time.perf_counter() - t0

    val_mask = (ds["period"] == "validation") & ds["eligible"]
    val_m = compute_metrics(ds["q_obs"][val_mask], res.q_m3_s[val_mask])

    val_indices = np.where(ds["period"] == "validation")[0]
    val_start = int(val_indices[0])
    val_end = int(val_indices[-1]) + 1
    cycle_starts = list(range(val_start + 6, val_end - 72, 24))

    obs_peaks, sim_peaks, rain_24h, soil_fills = [], [], [], []
    for c in cycle_starts:
        elig_win = ds["eligible"][c : c + 72]
        if np.sum(elig_win) < 65:
            continue
        obs_peaks.append(float(np.nanmax(ds["q_obs"][c : c + 72][elig_win])))
        sim_peaks.append(float(np.max(res.q_m3_s[c : c + 72])))
        rain_24h.append(_max_rolling_sum(ds["rain"][c : c + 72], 24))
        soil_fills.append(float(res.prod_fill_ratio[c] * 100.0))

    obs_arr = np.array(obs_peaks)
    sim_arr = np.array(sim_peaks)
    rain_arr = np.array(rain_24h)
    soil_arr = np.array(soil_fills)
    n_cycles = len(obs_arr)
    years = 6.0

    # Precompute GR4H stats per flow threshold
    gr4h_by_flow = {}
    for f_thr in FLOW_THRESHOLDS:
        obs_ev = obs_arr >= f_thr
        g_sc = score_contingency(obs_ev, sim_arr >= f_thr)
        gr4h_by_flow[f"{f_thr:.1f}"] = {
            "obs_event_days": int(obs_ev.sum()),
            "hits": g_sc["hits"],
            "false_alarms": g_sc["false_alarms"],
            "misses": g_sc["misses"],
            "pod": round(g_sc["pod"], 3),
            "far": round(g_sc["far"], 3),
            "csi": round(g_sc["csi"], 3),
        }

    # Precompute Naive Rain stats for every (flow_thr, rain_thr) pair
    naive_grid = {}
    for f_thr in FLOW_THRESHOLDS:
        f_key = f"{f_thr:.1f}"
        obs_ev = obs_arr >= f_thr
        naive_grid[f_key] = {}
        for r_thr in RAIN_THRESHOLDS:
            n_sc = score_contingency(obs_ev, rain_arr >= float(r_thr))
            g_fa = gr4h_by_flow[f_key]["false_alarms"]
            n_fa = n_sc["false_alarms"]
            fa_red = round((n_fa - g_fa) / n_fa * 100.0, 1) if n_fa > 0 else 0.0
            naive_grid[f_key][str(r_thr)] = {
                "hits": n_sc["hits"],
                "false_alarms": n_fa,
                "misses": n_sc["misses"],
                "pod": round(n_sc["pod"], 3),
                "far": round(n_sc["far"], 3),
                "csi": round(n_sc["csi"], 3),
                "fa_reduction_pct": fa_red,
                "fa_saved_total": n_fa - g_fa,
                "fa_saved_per_year": round((n_fa - g_fa) / years, 1),
            }

    # Find real contrast examples (dry false-alarm suppressed vs. wet flood caught)
    suppressed_mask = (rain_arr >= 20.0) & (obs_arr < 4.5) & (sim_arr < 4.5)
    caught_mask = (obs_arr >= 8.0) & (sim_arr >= 8.0) & (rain_arr < 20.0)
    sup_idx = int(np.argmax(np.where(suppressed_mask, rain_arr, -1.0)))
    cat_idx = int(np.argmax(np.where(caught_mask, obs_arr, -1.0)))

    payload = {
        "catchment": "River Ock at Abingdon (NRFA 39081)",
        "period": "2010–2015 Independent Holdout (6 years)",
        "evaluated_cycles": n_cycles,
        "parity_proof": {
            "kge": round(val_m["kge"], 6),
            "nse": round(val_m["nse"], 6),
            "rmse_m3_s": round(val_m["rmse_m3s"], 6),
            "vol_bias_pct": round(val_m["vol_bias_pct"], 4),
            "eligible_hours": val_m["n"],
            "runtime_17yr_s": round(elapsed_s, 2),
        },
        "flow_thresholds_m3_s": FLOW_THRESHOLDS,
        "rain_thresholds_mm_24h": RAIN_THRESHOLDS,
        "gr4h_by_flow": gr4h_by_flow,
        "naive_grid": naive_grid,
        "real_examples": {
            "dry_false_alarm_suppressed": {
                "rain_24h_mm": round(float(rain_arr[sup_idx]), 1),
                "soil_fill_pct": round(float(soil_arr[sup_idx]), 0),
                "obs_peak_m3_s": round(float(obs_arr[sup_idx]), 2),
                "gr4h_peak_m3_s": round(float(sim_arr[sup_idx]), 2),
            },
            "wet_flood_caught_below_rain_threshold": {
                "rain_24h_mm": round(float(rain_arr[cat_idx]), 1),
                "soil_fill_pct": round(float(soil_arr[cat_idx]), 0),
                "obs_peak_m3_s": round(float(obs_arr[cat_idx]), 2),
                "gr4h_peak_m3_s": round(float(sim_arr[cat_idx]), 2),
            },
        },
        "scientific_note": (
            "Perfect-precipitation hindcast (2010–2015) isolating antecedent soil-moisture "
            "hydrology skill vs. raw 24h rainfall thresholds. Live NWP uncertainty is handled "
            "by K4 ±20% rainfall & ±3h timing bands."
        ),
    }

    out_path = Path(__file__).resolve().parent.parent / "web" / "data" / "backtest_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported backtest summary ({out_path.stat().st_size} bytes) to {out_path}")
    print("Real contrast examples:", json.dumps(payload["real_examples"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
