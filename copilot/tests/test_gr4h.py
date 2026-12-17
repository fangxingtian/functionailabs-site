"""Unit and numerical-integrity tests for the pure-Python GR4H core."""

import time
import numpy as np

from src.gr4h import (
    GR4HParams,
    compute_unit_hydrographs,
    create_initial_state,
    run_gr4h,
)


def test_unit_hydrographs_sum_to_one():
    params = GR4HParams()
    uh1, uh2 = compute_unit_hydrographs(params.x4)
    assert np.isclose(uh1.sum(), 1.0, atol=1e-12)
    assert np.isclose(uh2.sum(), 1.0, atol=1e-12)
    assert np.all(uh1 >= 0.0)
    assert np.all(uh2 >= 0.0)


def test_exact_water_balance_conservation():
    """Verify total water mass balance including pending UH storage."""
    params = GR4HParams()
    init = create_initial_state(params, prod_fill=0.65, rout_fill=0.35)

    # 240-hour synthetic storm with rain pulse + PET
    rng = np.random.default_rng(42)
    precip = np.zeros(240, dtype=np.float64)
    precip[40:64] = rng.uniform(1.0, 5.0, size=24)
    pet = np.full(240, 0.08, dtype=np.float64)

    res = run_gr4h(precip, pet, params=params, initial_state=init)

    # Note: st_uh1[0] and st_uh2[0] were ALREADY consumed at the last step;
    # remaining pending UH storage is st_uh1[1:] and st_uh2[1:].
    init_storage = (
        init.prod_store
        + init.rout_store
        + float(init.uh1_states[1:].sum())
        + float(init.uh2_states[1:].sum())
    )
    final_storage = (
        res.final_state.prod_store
        + res.final_state.rout_store
        + float(res.final_state.uh1_states[1:].sum())
        + float(res.final_state.uh2_states[1:].sum())
    )

    inflows = float(precip.sum()) + float(res.exchange_mm_h.sum())
    outflows = float(res.actual_et_mm_h.sum()) + float(res.q_mm_h.sum())
    residual = (init_storage + inflows) - (final_storage + outflows)

    assert abs(residual) < 1e-10, f"Water balance residual too large: {residual}"
    assert np.max(np.abs(res.q_mm_h - (res.qr_mm_h + res.qd_mm_h))) < 1e-15


def test_exact_state_restart_invariance():
    """Splitting a run into warm-up + forecast must match a continuous run."""
    params = GR4HParams()
    init = create_initial_state(params, prod_fill=0.55, rout_fill=0.25)

    precip = np.zeros(300, dtype=np.float64)
    precip[50:80] = 2.5
    precip[200:224] = 3.2
    pet = np.full(300, 0.05, dtype=np.float64)

    full = run_gr4h(precip, pet, params=params, initial_state=init)

    part1 = run_gr4h(precip[:180], pet[:180], params=params, initial_state=init)
    part2 = run_gr4h(
        precip[180:], pet[180:], params=params, initial_state=part1.final_state
    )

    assert np.allclose(full.q_m3_s[180:], part2.q_m3_s, atol=1e-12, rtol=1e-12)
    assert np.isclose(
        full.final_state.prod_store, part2.final_state.prod_store, atol=1e-12
    )
    assert np.isclose(
        full.final_state.rout_store, part2.final_state.rout_store, atol=1e-12
    )


def test_antecedent_soil_wetness_amplifies_runoff():
    """Core FunctionMet thesis: identical storm on wet soil produces much higher peak runoff."""
    params = GR4HParams()
    precip = np.zeros(120, dtype=np.float64)
    precip[24:48] = 2.0  # 48 mm over 24 h
    pet = np.full(120, 0.05, dtype=np.float64)

    dry = run_gr4h(precip, pet, params=params, initial_state=create_initial_state(params, 0.25, 0.15))
    wet = run_gr4h(precip, pet, params=params, initial_state=create_initial_state(params, 0.85, 0.55))

    assert wet.q_m3_s.max() > 3.0 * dry.q_m3_s.max()


def test_runtime_speed_budget():
    """10-day (240 h) hourly forecast must execute well under 50 ms."""
    params = GR4HParams()
    precip = np.full(240, 0.5, dtype=np.float64)
    pet = np.full(240, 0.05, dtype=np.float64)

    t0 = time.perf_counter()
    run_gr4h(precip, pet, params=params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"GR4H 240h run took {elapsed_ms:.2f} ms (limit 50 ms)"
