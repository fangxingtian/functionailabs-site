"""Pure-Python / NumPy implementation of the hourly GR4H rainfall-runoff model.

Follows Mathevet (2005) / INRAE airGR `frun_GR4H` conventions:
- Hourly percolation denominator: 5.25 * X1
- Unit hydrograph S-curve exponent: D = 1.25
- Routing/direct split: B = 0.9 / 0.1
- Exact state carry-over (S, R, UH1 buffer, UH2 buffer) for seamless rolling runs.

Default calibrated parameters are pinned to Fangxing Tian's K3 River Ock
(NRFA 39081, Abingdon, 233.5978125 km²) independent-holdout release
(2010–2015 holdout: KGE 0.9538, NSE 0.9125, RMSE 0.559 m³/s, bias +1.53%).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np


# Calibrated K3 River Ock (NRFA 39081) parameters — frozen release K3-RELEASE-001
OCK_AREA_KM2: float = 233.5978125
OCK_K3_PARAMS = {
    "x1": 313.423527964820,   # Production store capacity (mm)
    "x2": -0.365451849984478, # Groundwater exchange coefficient (mm/h)
    "x3": 113.832398172044,   # One-hour-ahead routing store capacity (mm)
    "x4": 42.7573578072242,   # Unit hydrograph time base (hours)
}


@dataclass(frozen=True)
class GR4HParams:
    """Four parameters of the hourly GR4H hydrological model."""

    x1: float = OCK_K3_PARAMS["x1"]
    x2: float = OCK_K3_PARAMS["x2"]
    x3: float = OCK_K3_PARAMS["x3"]
    x4: float = OCK_K3_PARAMS["x4"]
    area_km2: float = OCK_AREA_KM2

    def validate(self) -> None:
        if self.x1 <= 0:
            raise ValueError(f"x1 must be > 0, got {self.x1}")
        if self.x3 <= 0:
            raise ValueError(f"x3 must be > 0, got {self.x3}")
        if self.x4 <= 0.5:
            raise ValueError(f"x4 must be > 0.5 hours, got {self.x4}")
        if self.area_km2 <= 0:
            raise ValueError(f"area_km2 must be > 0, got {self.area_km2}")


@dataclass
class GR4HState:
    """Complete internal state vector for exact GR4H restart invariance."""

    prod_store: float
    rout_store: float
    uh1_states: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    uh2_states: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    def copy(self) -> "GR4HState":
        return GR4HState(
            prod_store=float(self.prod_store),
            rout_store=float(self.rout_store),
            uh1_states=self.uh1_states.copy(),
            uh2_states=self.uh2_states.copy(),
        )


@dataclass
class GR4HResult:
    """Hourly GR4H simulation outputs and final state."""

    q_mm_h: np.ndarray
    q_m3_s: np.ndarray
    qr_mm_h: np.ndarray
    qd_mm_h: np.ndarray
    prod_store_mm: np.ndarray
    rout_store_mm: np.ndarray
    prod_fill_ratio: np.ndarray
    actual_et_mm_h: np.ndarray
    exchange_mm_h: np.ndarray
    final_state: GR4HState


def _sh1(t: float, x4: float, d: float = 1.25) -> float:
    if t <= 0.0:
        return 0.0
    if t < x4:
        return (t / x4) ** d
    return 1.0


def _sh2(t: float, x4: float, d: float = 1.25) -> float:
    if t <= 0.0:
        return 0.0
    if t < x4:
        return 0.5 * ((t / x4) ** d)
    if t < 2.0 * x4:
        return 1.0 - 0.5 * ((2.0 - t / x4) ** d)
    return 1.0


def compute_unit_hydrographs(x4: float, d: float = 1.25) -> tuple[np.ndarray, np.ndarray]:
    """Compute discrete hourly GR4H unit hydrograph ordinates UH1 and UH2."""
    n1 = max(1, int(math.ceil(x4)))
    n2 = max(2, int(math.ceil(2.0 * x4)))

    uh1 = np.empty(n1, dtype=np.float64)
    for k in range(1, n1 + 1):
        uh1[k - 1] = _sh1(float(k), x4, d) - _sh1(float(k - 1), x4, d)

    uh2 = np.empty(n2, dtype=np.float64)
    for k in range(1, n2 + 1):
        uh2[k - 1] = _sh2(float(k), x4, d) - _sh2(float(k - 1), x4, d)

    return uh1, uh2


def create_initial_state(
    params: GR4HParams,
    prod_fill: float = 0.5,
    rout_fill: float = 0.3,
) -> GR4HState:
    """Create a clean initial GR4H state from fractional store fills."""
    params.validate()
    uh1, uh2 = compute_unit_hydrographs(params.x4)
    return GR4HState(
        prod_store=float(np.clip(prod_fill, 0.0, 1.0) * params.x1),
        rout_store=float(np.clip(rout_fill, 0.0, 1.0) * params.x3),
        uh1_states=np.zeros(len(uh1), dtype=np.float64),
        uh2_states=np.zeros(len(uh2), dtype=np.float64),
    )


def run_gr4h(
    precip_mm_h: Sequence[float] | np.ndarray,
    pet_mm_h: Sequence[float] | np.ndarray,
    params: GR4HParams | None = None,
    initial_state: GR4HState | None = None,
) -> GR4HResult:
    """Run hourly GR4H forward over equal-length precipitation and PET series.

    Args:
        precip_mm_h: Hourly precipitation (mm/h).
        pet_mm_h: Hourly potential evapotranspiration (mm/h).
        params: GR4H parameters (defaults to calibrated K3 River Ock parameters).
        initial_state: Optional starting state for warm-continued simulations.

    Returns:
        GR4HResult with runoff (mm/h and m³/s), store trajectories, water balance
        components, and final internal state.
    """
    p_arr = np.asarray(precip_mm_h, dtype=np.float64)
    e_arr = np.asarray(pet_mm_h, dtype=np.float64)
    if p_arr.shape != e_arr.shape or p_arr.ndim != 1:
        raise ValueError("precip_mm_h and pet_mm_h must be 1D arrays of equal length")
    if np.any(p_arr < 0.0) or np.any(e_arr < 0.0):
        raise ValueError("precip_mm_h and pet_mm_h must be non-negative")

    cfg = params if params is not None else GR4HParams()
    cfg.validate()

    uh1, uh2 = compute_unit_hydrographs(cfg.x4)
    n1 = len(uh1)
    n2 = len(uh2)

    if initial_state is None:
        state = create_initial_state(cfg)
    else:
        state = initial_state.copy()
        if len(state.uh1_states) != n1 or len(state.uh2_states) != n2:
            raise ValueError(
                f"Initial UH buffer lengths ({len(state.uh1_states)}, {len(state.uh2_states)}) "
                f"do not match X4={cfg.x4} ({n1}, {n2})"
            )

    n_steps = len(p_arr)
    q_mm_h = np.empty(n_steps, dtype=np.float64)
    qr_mm_h = np.empty(n_steps, dtype=np.float64)
    qd_mm_h = np.empty(n_steps, dtype=np.float64)
    prod_store_mm = np.empty(n_steps, dtype=np.float64)
    rout_store_mm = np.empty(n_steps, dtype=np.float64)
    actual_et_mm_h = np.empty(n_steps, dtype=np.float64)
    exchange_mm_h = np.empty(n_steps, dtype=np.float64)

    s = state.prod_store
    r = state.rout_store
    st_uh1 = state.uh1_states
    st_uh2 = state.uh2_states

    x1 = cfg.x1
    x2 = cfg.x2
    x3 = cfg.x3
    inv_perc_scale = 1.0 / (5.25 * x1)
    b_split = 0.9

    for t in range(n_steps):
        p = p_arr[t]
        e = e_arr[t]

        # 1. Interception & Production Store
        if p >= e:
            pn = p - e
            ws = min(pn / x1, 13.0)
            tws = math.tanh(ws)
            sr = s / x1
            ps = x1 * (1.0 - sr * sr) * tws / (1.0 + sr * tws)
            s = s + ps
            pr = pn - ps
            ae = e
        else:
            en = e - p
            ws = min(en / x1, 13.0)
            tws = math.tanh(ws)
            sr = s / x1
            es = s * (2.0 - sr) * tws / (1.0 + (1.0 - sr) * tws)
            s = max(0.0, s - es)
            pr = 0.0
            ae = p + es

        # 2. Percolation (hourly GR4H denominator = 5.25 * X1)
        perc_ratio = s * inv_perc_scale
        perc = s * (1.0 - (1.0 + perc_ratio ** 4) ** (-0.25))
        s = s - perc
        pr_total = pr + perc

        # 3. Unit Hydrograph Convolution (UH1: 90%, UH2: 10%)
        pr_uh1 = b_split * pr_total
        pr_uh2 = (1.0 - b_split) * pr_total

        for k in range(n1 - 1):
            st_uh1[k] = st_uh1[k + 1] + uh1[k] * pr_uh1
        st_uh1[n1 - 1] = uh1[n1 - 1] * pr_uh1
        q9 = st_uh1[0]

        for k in range(n2 - 1):
            st_uh2[k] = st_uh2[k + 1] + uh2[k] * pr_uh2
        st_uh2[n2 - 1] = uh2[n2 - 1] * pr_uh2
        q1 = st_uh2[0]

        # 4. Groundwater Exchange & Routing Store
        f_exch = x2 * ((r / x3) ** 3.5)
        r_before = r + q9 + f_exch
        if r_before < 0.0:
            actual_f_r = -(r + q9)
            r_mid = 0.0
        else:
            actual_f_r = f_exch
            r_mid = r_before

        qr = r_mid * (1.0 - (1.0 + (r_mid / x3) ** 4) ** (-0.25))
        r = r_mid - qr

        # 5. Direct Flow Branch
        qd_raw = q1 + f_exch
        if qd_raw < 0.0:
            actual_f_d = -q1
            qd = 0.0
        else:
            actual_f_d = f_exch
            qd = qd_raw

        q_tot = qr + qd

        q_mm_h[t] = q_tot
        qr_mm_h[t] = qr
        qd_mm_h[t] = qd
        prod_store_mm[t] = s
        rout_store_mm[t] = r
        actual_et_mm_h[t] = ae
        exchange_mm_h[t] = actual_f_r + actual_f_d

    q_m3_s = q_mm_h * (cfg.area_km2 / 3.6)
    final_state = GR4HState(
        prod_store=s,
        rout_store=r,
        uh1_states=st_uh1.copy(),
        uh2_states=st_uh2.copy(),
    )

    return GR4HResult(
        q_mm_h=q_mm_h,
        q_m3_s=q_m3_s,
        qr_mm_h=qr_mm_h,
        qd_mm_h=qd_mm_h,
        prod_store_mm=prod_store_mm,
        rout_store_mm=rout_store_mm,
        prod_fill_ratio=prod_store_mm / x1,
        actual_et_mm_h=actual_et_mm_h,
        exchange_mm_h=exchange_mm_h,
        final_state=final_state,
    )
