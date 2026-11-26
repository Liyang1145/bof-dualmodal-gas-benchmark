"""Automated 4-Gate Zero-Leakage Causality Auditor for Challenger Predictors.

Any model submitted to the BOF Dual-Modal Flue-Gas Benchmark MUST pass all 4 gates:
  G1: Future Spectrum & Clock Prefix Invariance (truncate heat at cut -> 0.0 diff on 0..cut-1)
  G2: Future Flue-Gas Corruption Invariance (set gas[t > t_cut] = 999.0 -> 0.0 diff on t <= t_cut)
  G3: Unscheduled Gas Masking Invariance (set all non-probe gas rows to NaN -> 0.0 diff)
  G4: Inference Latency Check (CPU ms/frame <= 50.0 ms for real-time 0.5 s deployment)
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Tuple
import numpy as np

from .clock import forward_pulse_clock, scheduled_probe_rows


def audit_predictor_causality(
    predict_fn: Callable[[Dict[str, np.ndarray], float, float], Tuple[np.ndarray, np.ndarray]],
    sample_heat: Dict[str, np.ndarray],
    period_s: float = 30.0,
    offset_s: float = 0.0,
    cut_index: int = 193,
) -> Dict[str, object]:
    """Run all 4 causality gates on a predictor callable.

    `predict_fn(heat_dict, period_s, offset_s)` must return `(pred_no_probe, pred_with_probe)`,
    each of shape `(T, 2)` for `(CO2, CO)` in m^3/s.
    `heat_dict` keys: `t`, `O`, `X`, `M`, `gas` (may contain NaN at unscheduled rows), `family`.
    """
    n = len(sample_heat["t"])
    cut = min(max(10, cut_index), n - 10)

    # Baseline full run + CPU latency benchmark
    t0 = time.perf_counter()
    base_a, base_b = predict_fn(sample_heat, period_s, offset_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / max(n, 1)

    base_a = np.asarray(base_a, dtype=np.float64)
    base_b = np.asarray(base_b, dtype=np.float64)
    assert base_a.shape == (n, 2) and base_b.shape == (n, 2), f"Expected shape ({n}, 2)"

    # Gate 1: Prefix truncation invariance (both clock and predictor outputs)
    t_full = forward_pulse_clock(sample_heat["O"])["t"]
    t_cut = forward_pulse_clock(sample_heat["O"][:cut])["t"]
    clock_prefix_err = float(np.max(np.abs(t_full[:cut] - t_cut)))

    trunc_heat = {
        k: (v[:cut].copy() if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == n else v)
        for k, v in sample_heat.items()
    }
    trunc_a, trunc_b = predict_fn(trunc_heat, period_s, offset_s)
    g1_err_a = float(np.max(np.abs(base_a[:cut] - trunc_a)))
    g1_err_b = float(np.max(np.abs(base_b[:cut] - trunc_b)))
    g1_pass = (clock_prefix_err == 0.0) and (g1_err_a <= 1e-10) and (g1_err_b <= 1e-10)

    # Gate 2: Future flue-gas corruption invariance
    corrupt_heat = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample_heat.items()}
    corrupt_heat["gas"] = corrupt_heat["gas"].astype(np.float64).copy()
    corrupt_heat["gas"][cut:] = 999.0
    corr_a, corr_b = predict_fn(corrupt_heat, period_s, offset_s)
    g2_err_a = float(np.max(np.abs(base_a - corr_a)))        # No-probe must ignore ALL gas!
    g2_err_b = float(np.max(np.abs(base_b[:cut] - corr_b[:cut])))  # Probe must ignore future gas!
    g2_pass = (g2_err_a <= 1e-10) and (g2_err_b <= 1e-10)

    # Gate 3: Unscheduled gas masking invariance (only scheduled probe ticks remain visible)
    seen = scheduled_probe_rows(sample_heat["t"], period_s=period_s, offset_s=offset_s)
    masked_heat = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample_heat.items()}
    masked_gas = np.full_like(sample_heat["gas"], np.nan, dtype=np.float64)
    masked_gas[seen] = sample_heat["gas"][seen]
    masked_heat["gas"] = masked_gas
    mask_a, mask_b = predict_fn(masked_heat, period_s, offset_s)
    g3_err_a = float(np.max(np.abs(base_a - mask_a)))
    g3_err_b = float(np.max(np.abs(base_b - mask_b)))
    g3_pass = (g3_err_a <= 1e-10) and (g3_err_b <= 1e-10)

    # Gate 4: Real-time CPU latency
    g4_pass = ms_per_frame <= 50.0

    passed = bool(g1_pass and g2_pass and g3_pass and g4_pass)
    return {
        "passed": passed,
        "gates": {
            "G1_prefix_invariance": {
                "passed": g1_pass,
                "clock_err": clock_prefix_err,
                "track_a_err": g1_err_a,
                "track_b_err": g1_err_b,
            },
            "G2_future_gas_invariance": {
                "passed": g2_pass,
                "track_a_all_gas_err": g2_err_a,
                "track_b_future_gas_err": g2_err_b,
            },
            "G3_unscheduled_gas_masking": {
                "passed": g3_pass,
                "scheduled_probes_count": int(len(seen)),
                "track_a_err": g3_err_a,
                "track_b_err": g3_err_b,
            },
            "G4_realtime_latency": {
                "passed": g4_pass,
                "ms_per_frame": round(ms_per_frame, 4),
                "limit_ms": 50.0,
            },
        },
    }
