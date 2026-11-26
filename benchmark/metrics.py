"""Official 100-Point Comprehensive Challenge Score (CCS) & Statistical Audit Engine.

Anchors (universal 30 s HoldLast naive baseline on 10-heat forward/30s primary benchmark):
  REF_CO2 = 2.317 m^3/s
  REF_CO  = 4.833 m^3/s
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

REF_CO2 = 2.317
REF_CO = 4.833
MAX_PROBE_VISITS_30S = 263
MAX_LATENCY_MS = 50.0


def clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def nmae(co2_mae: float, co_mae: float) -> float:
    """Scale-normalized dual-gas MAE relative to 30 s HoldLast baseline (HoldLast = 1.000)."""
    return 0.5 * (float(co2_mae) / REF_CO2 + float(co_mae) / REF_CO)


def regression_metrics_1d(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(true)
    if not np.any(ok):
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "p90": float("nan")}
    err = pred[ok] - true[ok]
    ae = np.abs(err)
    y = true[ok]
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(ok.sum()),
        "mae": float(np.mean(ae)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
        "p90": float(np.percentile(ae, 90)),
    }


def paired_heat_test(baseline_maes: Sequence[float], candidate_maes: Sequence[float], seed: int = 20261127) -> Dict[str, float]:
    """Exact 2^H paired sign-flip permutation test + cluster bootstrap 95% CI on per-heat MAE gains.
    Positive difference means candidate improved over baseline (baseline_mae - candidate_mae > 0).
    """
    b = np.asarray(baseline_maes, dtype=np.float64)
    c = np.asarray(candidate_maes, dtype=np.float64)
    assert len(b) == len(c) and len(b) > 0
    diff = b - c
    mean_diff = float(diff.mean())

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(diff), size=(20000, len(diff)))
    boot_means = diff[boot_idx].mean(axis=1)

    if len(diff) <= 14:
        signs = np.asarray(list(product((-1.0, 1.0), repeat=len(diff))), dtype=np.float64)
        perm_means = (signs @ diff) / len(diff)
    else:
        signs = rng.choice((-1.0, 1.0), size=(20000, len(diff)))
        perm_means = (signs @ diff) / len(diff)
    p_val = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))

    return {
        "mean_gain": round(mean_diff, 5),
        "ci95_low": round(float(np.quantile(boot_means, 0.025)), 5),
        "ci95_high": round(float(np.quantile(boot_means, 0.975)), 5),
        "heats_better": int(np.sum(diff > 1e-5)),
        "heats_tied": int(np.sum(np.abs(diff) <= 1e-5)),
        "heats_worse": int(np.sum(diff < -1e-5)),
        "sign_flip_p": round(p_val, 5),
    }


def compute_ccs(
    *,
    track_a_row_mae: Tuple[float, float],
    track_a_heat_mae: Optional[Tuple[float, float]] = None,
    track_b_row_mae: Tuple[float, float],
    track_b_heat_mae: Optional[Tuple[float, float]] = None,
    fast_ramp_b_mae: Tuple[float, float],
    gas_fresh_b_mae: Tuple[float, float],
    att5_b_mae: Tuple[float, float],
    phase_shift_b_mae: Optional[Tuple[float, float]] = None,
    held_batch_b_mae: Optional[Tuple[float, float]] = None,
    no_optics_track_a_mae: Optional[Tuple[float, float]] = None,
    n_submodels: int = 1,
    n_stage_knots: int = 1,
    latency_ms_per_frame: float = 1.0,
    causality_passed: bool = True,
    probe_visits_30s: int = MAX_PROBE_VISITS_30S,
) -> Dict[str, object]:
    """Compute the official 100-Point Comprehensive Challenge Score (CCS) & Parsimony Breakdown.

    Dimensions:
      D1 (25 pts): Track A No-Probe Real-Time Accuracy (balanced 50% row + 50% equal-heat nMAE)
      D2 (35 pts): Track B 30 s Sparse-Probe Closed-Loop Accuracy (balanced 50% row + 50% equal-heat nMAE)
      D3 (20 pts): Hard-Regime & Shift Robustness (fast_ramp, gas_fresh, Att 5 drop-frame, phase/batch shift)
      D4 (10 pts): Verified Optical Contribution on Track A (requires matched no-optics ablation)
      D5 (10 pts): Occam Parsimony & Real-Time CPU Efficiency (penalizes bloated submodel × stage stacking)
    """
    if not causality_passed:
        return {"qualified": False, "reason": "FAILED_CAUSALITY_GATE", "ccs": 0.0}
    if probe_visits_30s > MAX_PROBE_VISITS_30S:
        return {
            "qualified": False,
            "reason": f"EXCEEDED_PROBE_BUDGET ({probe_visits_30s} > {MAX_PROBE_VISITS_30S})",
            "ccs": 0.0,
        }

    # Balanced nMAE (50% pooled row-weighted + 50% unweighted 10-heat mean)
    nmae_a_row = nmae(*track_a_row_mae)
    nmae_a_heat = nmae(*track_a_heat_mae) if track_a_heat_mae is not None else nmae_a_row
    nmae_a = 0.5 * (nmae_a_row + nmae_a_heat)

    nmae_b_row = nmae(*track_b_row_mae)
    nmae_b_heat = nmae(*track_b_heat_mae) if track_b_heat_mae is not None else nmae_b_row
    nmae_b = 0.5 * (nmae_b_row + nmae_b_heat)

    # D1: Track A (25 pts) — nMAE 1.20 -> 0 pts, nMAE 0.50 -> 25 pts
    d1 = 25.0 * clip01(1.0 - (nmae_a - 0.50) / 0.70)

    # D2: Track B (35 pts) — nMAE 1.00 (HoldLast 30s) -> 0 pts, nMAE 0.30 -> 35 pts
    d2 = 35.0 * clip01(1.0 - (nmae_b - 0.30) / 0.70)

    # D3: Hard-Regime & Shift Robustness (20 pts = 4 x 5 pts)
    n_fast = nmae(*fast_ramp_b_mae)
    n_fresh = nmae(*gas_fresh_b_mae)
    n_att5 = nmae(*att5_b_mae)
    s_fast = 5.0 * clip01(1.0 - (n_fast - 0.30) / 0.85)    # HoldLast fast_ramp ~1.18 -> 0
    s_fresh = 5.0 * clip01(1.0 - (n_fresh - 0.30) / 0.75)  # HoldLast gas_fresh ~1.04 -> 0
    s_att5 = 5.0 * clip01(1.0 - (n_att5 - 0.35) / 0.70)    # HoldLast Att5 ~1.03 -> 0

    # Sub-check 4: Phase-shift & Held-batch generalization (defaults conservatively to 75% of D2 ratio if omitted)
    shift_terms = []
    if phase_shift_b_mae is not None:
        shift_terms.append(clip01(1.0 - (nmae(*phase_shift_b_mae) - 0.30) / 0.70))
    if held_batch_b_mae is not None:
        shift_terms.append(clip01(1.0 - (nmae(*held_batch_b_mae) - 0.32) / 0.73))
    s_shift = 5.0 * (float(np.mean(shift_terms)) if shift_terms else 0.70 * (d2 / 35.0))
    d3 = s_fast + s_fresh + s_att5 + s_shift

    # D4: Verified Optical Contribution on Track A (10 pts)
    # Rewards genuine nMAE reduction when adding flame spectra to matched no-optics baseline
    if no_optics_track_a_mae is not None:
        nmae_no_opt = nmae(*no_optics_track_a_mae)
        opt_delta = nmae_no_opt - nmae_a_row
        d4 = 10.0 * clip01(opt_delta / 0.12)
    else:
        opt_delta = 0.0
        d4 = 0.0

    # D5: Occam Parsimony & Real-Time Efficiency (10 pts)
    c_eff = max(1, int(n_submodels)) * max(1, int(n_stage_knots))
    simplicity = clip01(1.0 - (np.log2(1.0 + c_eff) - 2.0) / 6.0)
    rt_ok = 1.0 if float(latency_ms_per_frame) <= MAX_LATENCY_MS else 0.0
    d5 = 10.0 * simplicity * rt_ok

    ccs = d1 + d2 + d3 + d4 + d5
    occam_eligible = (c_eff <= 10) and (float(latency_ms_per_frame) <= 10.0)

    return {
        "qualified": True,
        "ccs": round(ccs, 2),
        "occam_eligible": occam_eligible,
        "effective_complexity": c_eff,
        "nmae_track_a": round(nmae_a, 4),
        "nmae_track_b": round(nmae_b, 4),
        "optical_nmae_gain_track_a": round(opt_delta, 4),
        "breakdown": {
            "D1_track_a_25": round(d1, 2),
            "D2_track_b_35": round(d2, 2),
            "D3_robustness_20": round(d3, 2),
            "D4_optical_value_10": round(d4, 2),
            "D5_parsimony_10": round(d5, 2),
        },
        "d3_detail": {
            "fast_ramp_5": round(s_fast, 2),
            "gas_fresh_5": round(s_fresh, 2),
            "att5_drop_frame_5": round(s_att5, 2),
            "shift_and_batch_5": round(s_shift, 2),
        },
    }
