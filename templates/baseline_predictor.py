"""Minimal strictly-causal reference predictor template passing all 4 zero-leakage gates.

Includes an Exact Continuous-Time 1D Ornstein-Uhlenbeck Kalman bias filter:
  phi(dt) = exp(-dt / tau)
  Q(dt)   = q * tau * (1 - exp(-2 * dt / tau)) / 2    (exact SDE variance integral)
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from benchmark.clock import align_targets, scheduled_probe_rows


def exact_ou_kalman_replay(
    t: np.ndarray,
    arrival: np.ndarray,
    gas: np.ndarray,
    base_pred: np.ndarray,
    period_s: float = 30.0,
    offset_s: float = 0.0,
    q_proc: Tuple[float, float] = (0.04, 0.30),
    r_meas: Tuple[float, float] = (1.8, 12.0),
    tau_mem: Tuple[float, float] = (90.0, 90.0),
) -> np.ndarray:
    """Strictly causal sparse-probe 1D continuous-time OU-Kalman filter (exact variance)."""
    seen = scheduled_probe_rows(t, period_s=period_s, offset_s=offset_s)
    bias = np.zeros(2, dtype=np.float64)
    P = np.array([10.0, 40.0], dtype=np.float64)
    q_arr = np.asarray(q_proc, dtype=np.float64)
    r_arr = np.asarray(r_meas, dtype=np.float64)
    tau_arr = np.asarray(tau_mem, dtype=np.float64)

    bias_hist = []
    last_t = None
    for row in seen:
        tm = float(t[row])
        dt_obs = max(0.5, tm - last_t) if last_t is not None else period_s
        last_t = tm
        k = int(np.searchsorted(arrival, tm))
        if k < len(t) and tm >= arrival[0] - 1e-9 and k <= row and np.all(np.isfinite(gas[row])):
            p_old = np.array([np.interp(tm, arrival[:row + 1], base_pred[:row + 1, g]) for g in range(2)])
            innov = gas[row] - p_old
            phi = np.where(np.isfinite(tau_arr), np.exp(-dt_obs / tau_arr), 1.0)
            # Exact continuous-time OU variance integral: q * tau * (1 - exp(-2*dt/tau)) / 2
            q_exact = np.where(
                np.isfinite(tau_arr),
                q_arr * tau_arr * (-np.expm1(-2.0 * dt_obs / tau_arr)) * 0.5,
                q_arr * dt_obs,
            )
            b_pred = phi * bias
            P_pred = (phi * phi) * P + q_exact
            K = P_pred / (P_pred + r_arr)
            bias = b_pred + K * (innov - b_pred)
            P = (1.0 - K) * P_pred
        bias_hist.append(bias.copy())

    prev = np.searchsorted(seen, np.arange(len(t)), side="left") - 1
    ok = prev >= 0
    adjusted = base_pred.astype(np.float64).copy()
    if bias_hist and np.any(ok):
        bh = np.asarray(bias_hist)
        elapsed = np.maximum(0.0, t[ok] - t[seen[prev[ok]]])
        decay = np.where(np.isfinite(tau_arr)[None, :], np.exp(-elapsed[:, None] / tau_arr[None, :]), 1.0)
        adjusted[ok] += bh[prev[ok]] * decay
    return np.maximum(0.0, adjusted)


class MinimalCausalBaseline:
    """Example 2-component predictor (O2-curve prior + Exact OU-Kalman) passing all 4 gates."""

    def __init__(self, o2_grid: np.ndarray, mean_curve: np.ndarray):
        self.o2_grid = np.asarray(o2_grid, dtype=np.float64)
        self.mean_curve = np.asarray(mean_curve, dtype=np.float64)

    def predict(
        self, heat: Dict[str, np.ndarray], period_s: float = 30.0, offset_s: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        t = heat["t"]
        O = heat["O"]
        gas = heat["gas"]
        al = align_targets(t, O, np.nan_to_num(gas, nan=0.0), lag_mode="30")
        base = np.column_stack([
            np.interp(O, self.o2_grid, self.mean_curve[:, 0]),
            np.interp(O, self.o2_grid, self.mean_curve[:, 1]),
        ])
        base = np.maximum(0.0, base)
        closed = exact_ou_kalman_replay(t, al["arrival"], gas, base, period_s=period_s, offset_s=offset_s)
        return base, closed
