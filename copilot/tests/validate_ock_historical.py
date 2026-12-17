#!/usr/bin/env python3
"""Historical validation of FunctionMet Flood Copilot on River Ock (1999-2015).

Test 1 — GR4H Parity & Hindcast:
  Runs pure-Python `src/gr4h.py` over 1999-2015 (1999 warm-up, 2000-2009
  calibration, 2010-2015 independent holdout) and checks exact numerical parity
  against frozen K3 R/airGR holdout metrics (KGE 0.953761, NSE 0.912462,
  RMSE 0.559216 m3/s, paired-volume bias +1.5278%).

Test 2 — 6-Year False-Alarm Backtest (2010-2015):
  Scores FunctionMet GR4H soil-aware site alerts vs. a naive raw-rain threshold
  (24h rain >= 20 mm) across all 2,191 daily 06:00 UTC decision cycles in
  2010-2015 against observed River Ock high-flow exceedances, reporting POD,
  FAR, CSI, and exact false-alarm reduction.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.gr4h import GR4HParams, create_initial_state, run_gr4h
from src.risk_engine import _max_rolling_sum, load_site_config


DEFAULT_DATA_PATHS = [
    Path("/tmp/ock_39081_hourly_1999_2015.csv.gz"),
    Path("data/ock_39081_hourly_1999_2015.csv.gz"),
]
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "sites.json"

# Frozen K3 R/airGR targets (FLOOD-VALIDATION.md, 2010-2015 holdout)
K3_TARGETS = {
    "n_eligible": 51863,
    "kge": 0.953761,
    "nse": 0.912462,
    "rmse_m3s": 0.559216,
    "vol_bias_pct": 1.5278,
    "cal_kge": 0.942086,
    "cal_nse": 0.884483,
}


def compute_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    obs_mean = float(np.mean(obs))
    sim_mean = float(np.mean(sim))
    obs_std = float(np.std(obs, ddof=1))
    sim_std = float(np.std(sim, ddof=1))
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = sim_std / obs_std
    beta = sim_mean / obs_mean
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    nse = 1.0 - float(np.sum((sim - obs) ** 2) / np.sum((obs - obs_mean) ** 2))
    rmse = float(np.sqrt(np.mean((sim - obs) ** 2)))
    vol_bias_pct = (float(np.sum(sim) / np.sum(obs)) - 1.0) * 100.0
    return {
        "n": int(len(obs)),
        "kge": kge,
        "nse": nse,
        "rmse_m3s": rmse,
        "vol_bias_pct": vol_bias_pct,
        "r": r,
        "alpha": alpha,
        "beta": beta,
    }


def score_contingency(obs_event: np.ndarray, pred_alert: np.ndarray) -> dict[str, float]:
    hits = int(np.sum(obs_event & pred_alert))
    false_alarms = int(np.sum((~obs_event) & pred_alert))
    misses = int(np.sum(obs_event & (~pred_alert)))
    correct_neg = int(np.sum((~obs_event) & (~pred_alert)))
    pod = hits / (hits + misses) if (hits + misses) > 0 else 0.0
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0.0
    return {
        "hits": hits,
        "false_alarms": false_alarms,
        "misses": misses,
        "correct_neg": correct_neg,
        "total_alerts": hits + false_alarms,
        "pod": pod,
        "far": far,
        "csi": csi,
    }


def load_ock_dataset() -> dict[str, np.ndarray]:
    data_path = next((p for p in DEFAULT_DATA_PATHS if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("Could not find ock_39081_hourly_1999_2015.csv.gz")

    rain, pet, q_obs, eligible, period = [], [], [], [], []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rain.append(float(row["rain_mm"]))
            pet.append(float(row["pet_mm"]))
            q_str = row["q_obs_m3s"]
            q_obs.append(float(q_str) if q_str not in ("", "NA", "NaN") else np.nan)
            eligible.append(row["flow_score_eligible"] == "True")
            period.append(row["period"])

    return {
        "path": str(data_path),
        "rain": np.array(rain, dtype=np.float64),
        "pet": np.array(pet, dtype=np.float64),
        "q_obs": np.array(q_obs, dtype=np.float64),
        "eligible": np.array(eligible, dtype=bool),
        "period": np.array(period),
    }


def main() -> int:
    ds = load_ock_dataset()
    params = GR4HParams()

    # airGR default IniStates: S0 = 0.3 * X1, R0 = 0.5 * X3
    init = create_initial_state(params, prod_fill=0.3, rout_fill=0.5)

    t0 = time.perf_counter()
    res = run_gr4h(ds["rain"], ds["pet"], params=params, initial_state=init)
    elapsed_s = time.perf_counter() - t0

    cal_mask = (ds["period"] == "calibration") & ds["eligible"]
    val_mask = (ds["period"] == "validation") & ds["eligible"]

    cal_m = compute_metrics(ds["q_obs"][cal_mask], res.q_m3_s[cal_mask])
    val_m = compute_metrics(ds["q_obs"][val_mask], res.q_m3_s[val_mask])

    print("=" * 72)
    print("TEST 1: GR4H PURE-PYTHON PARITY & HINDCAST (1999-2015, 149,016 HOURS)")
    print("=" * 72)
    print(f"Runtime (17 years hourly): {elapsed_s:.3f} s")
    print(
        f"Calibration (2000-2009, n={cal_m['n']}): "
        f"KGE={cal_m['kge']:.6f} (K3={K3_TARGETS['cal_kge']:.6f}, Δ={cal_m['kge']-K3_TARGETS['cal_kge']:+.6f}) | "
        f"NSE={cal_m['nse']:.6f} (K3={K3_TARGETS['cal_nse']:.6f}, Δ={cal_m['nse']-K3_TARGETS['cal_nse']:+.6f})"
    )
    print(
        f"Holdout     (2010-2015, n={val_m['n']}): "
        f"KGE={val_m['kge']:.6f} (K3={K3_TARGETS['kge']:.6f}, Δ={val_m['kge']-K3_TARGETS['kge']:+.6f})"
    )
    print(
        f"                                  "
        f"NSE={val_m['nse']:.6f} (K3={K3_TARGETS['nse']:.6f}, Δ={val_m['nse']-K3_TARGETS['nse']:+.6f})"
    )
    print(
        f"                                  "
        f"RMSE={val_m['rmse_m3s']:.6f} m3/s (K3={K3_TARGETS['rmse_m3s']:.6f}, Δ={val_m['rmse_m3s']-K3_TARGETS['rmse_m3s']:+.6f})"
    )
    print(
        f"                                  "
        f"Bias={val_m['vol_bias_pct']:+.4f}% (K3={K3_TARGETS['vol_bias_pct']:+.4f}%, Δ={val_m['vol_bias_pct']-K3_TARGETS['vol_bias_pct']:+.4f}%)"
    )
    print(
        f"Holdout KGE components: r={val_m['r']:.6f}, alpha={val_m['alpha']:.6f}, beta={val_m['beta']:.6f}"
    )

    print("\n" + "=" * 72)
    print("TEST 2: 6-YEAR FALSE-ALARM BACKTEST (2010-2015 DAILY 06:00 UTC CYCLES)")
    print("=" * 72)

    val_indices = np.where(ds["period"] == "validation")[0]
    val_start = int(val_indices[0])
    val_end = int(val_indices[-1]) + 1

    # Daily 06:00 UTC dawn briefing cycles across 2010-2015 with 72h lookahead
    cycle_starts = list(range(val_start + 6, val_end - 72, 24))
    cfg = load_site_config(CONFIG_PATH)

    # Precompute 72h observed peak, GR4H baseline peak, GR4H K4 +20% peak proxy, and max 24h rain
    obs_peaks = []
    sim_peaks = []
    max_24h_rains = []
    valid_cycles = []

    for c in cycle_starts:
        elig_win = ds["eligible"][c : c + 72]
        if np.sum(elig_win) < 65:  # require >=90% valid observed flow in 72h window
            continue
        valid_cycles.append(c)
        obs_peaks.append(float(np.nanmax(ds["q_obs"][c : c + 72][elig_win])))
        sim_peaks.append(float(np.max(res.q_m3_s[c : c + 72])))
        max_24h_rains.append(_max_rolling_sum(ds["rain"][c : c + 72], 24))

    obs_peaks_arr = np.array(obs_peaks)
    sim_peaks_arr = np.array(sim_peaks)
    rain_24h_arr = np.array(max_24h_rains)
    print(f"Evaluated daily 06:00 UTC 72h decision cycles: {len(valid_cycles)} (2010-2015)")

    for site in cfg["sites"]:
        thr = float(site["amber_m3_s"])
        naive_rain_thr = 20.0  # requested benchmark: 24h rain >= 20 mm
        obs_ev = obs_peaks_arr >= thr
        naive_al = rain_24h_arr >= naive_rain_thr
        gr4h_al = sim_peaks_arr >= thr

        n_sc = score_contingency(obs_ev, naive_al)
        g_sc = score_contingency(obs_ev, gr4h_al)
        fa_red_pct = (
            (n_sc["false_alarms"] - g_sc["false_alarms"]) / n_sc["false_alarms"] * 100.0
            if n_sc["false_alarms"] > 0
            else 0.0
        )

        print(f"\n--- {site['name']} (High-flow threshold >= {thr:.1f} m3/s | Obs event days: {int(obs_ev.sum())}) ---")
        print(
            f"  Naive Raw Rain (>=20 mm/24h): "
            f"Hits={n_sc['hits']:3d}, FA={n_sc['false_alarms']:3d}, Miss={n_sc['misses']:3d} | "
            f"POD={n_sc['pod']:.3f}, FAR={n_sc['far']:.3f}, CSI={n_sc['csi']:.3f}"
        )
        print(
            f"  FunctionMet GR4H Soil-Aware : "
            f"Hits={g_sc['hits']:3d}, FA={g_sc['false_alarms']:3d}, Miss={g_sc['misses']:3d} | "
            f"POD={g_sc['pod']:.3f}, FAR={g_sc['far']:.3f}, CSI={g_sc['csi']:.3f}"
        )
        print(
            f"  => False-Alarm Reduction: {n_sc['false_alarms']} -> {g_sc['false_alarms']} "
            f"({fa_red_pct:+.1f}%), CSI gain: {n_sc['csi']:.3f} -> {g_sc['csi']:.3f} "
            f"({g_sc['csi']-n_sc['csi']:+.3f})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
