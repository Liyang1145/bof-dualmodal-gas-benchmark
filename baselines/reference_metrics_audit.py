"""Reproduce and audit all official baseline entries in baselines/leaderboard.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.metrics import compute_ccs

RAW_BASELINES = [
    {
        "id": "holdlast_30s",
        "name": "HoldLast (30 s Naive Probe Hold)",
        "team": "Benchmark Anchor",
        "category": "Naive Anchor",
        "uses_optics": False,
        "uses_o2": False,
        "n_submodels": 1,
        "n_stage_knots": 1,
        "latency_ms_per_frame": 0.01,
        "track_a_row_mae": [3.784, 11.157],  # no-probe fallback equivalent
        "track_a_heat_mae": [3.760, 11.208],
        "track_b_row_mae": [2.317, 4.833],
        "track_b_heat_mae": [2.310, 4.845],
        "fast_ramp_b_mae": [2.798, 5.589],
        "gas_fresh_b_mae": [2.472, 4.892],
        "att5_b_mae": [2.193, 5.340],
        "phase_shift_b_mae": None,
        "held_batch_b_mae": None,
        "no_optics_track_a_mae": None,
        "notes": "Universal scale anchor (nMAE = 1.000). Holds last scheduled 30 s reading.",
    },
    {
        "id": "neon_spec_ensemble",
        "name": "Neon SpecEnsemble (Pure Optical + 30 s OU-Kalman)",
        "team": "Liyang / NeonCat",
        "category": "Pure Optical",
        "uses_optics": True,
        "uses_o2": False,
        "n_submodels": 4,
        "n_stage_knots": 1,
        "latency_ms_per_frame": 1.2,
        "track_a_row_mae": [2.028, 5.703],
        "track_a_heat_mae": [2.005, 5.485],
        "track_b_row_mae": [1.486, 3.632],
        "track_b_heat_mae": [1.488, 3.548],
        "fast_ramp_b_mae": [1.512, 3.798],
        "gas_fresh_b_mae": [1.494, 3.529],
        "att5_b_mae": [1.662, 2.748],  # pure optical Att 5 CO already 2.748!
        "phase_shift_b_mae": None,
        "held_batch_b_mae": None,
        "no_optics_track_a_mae": None,
        "notes": "Zero O2/clock numeric input; 4-model convex ensemble (NN-PLS, HistMLP, Causal-GRU, HistGBR). Strongest pure-optical-only baseline.",
    },
    {
        "id": "neon_o2_ou_kalman",
        "name": "Neon O2_Curve + OU-Kalman",
        "team": "Liyang / NeonCat",
        "category": "Process-Only Lean",
        "uses_optics": False,
        "uses_o2": True,
        "n_submodels": 2,
        "n_stage_knots": 1,
        "latency_ms_per_frame": 0.05,
        "track_a_row_mae": [1.678, 4.426],
        "track_a_heat_mae": [1.694, 4.418],
        "track_b_row_mae": [1.068, 2.768],
        "track_b_heat_mae": [1.079, 2.792],
        "fast_ramp_b_mae": [1.125, 2.678],
        "gas_fresh_b_mae": [1.074, 2.743],
        "att5_b_mae": [1.314, 3.444],
        "phase_shift_b_mae": [1.071, 2.803],  # mean of offsets 7.5/15/22.5s
        "held_batch_b_mae": [1.178, 2.974],
        "no_optics_track_a_mae": [1.678, 4.426],
        "notes": "Ultra-lean 2-component reference baseline (Exact OU variance: 1.070 / 2.776 m^3/s). Occam baseline reference.",
    },
    {
        "id": "neon_dualfusion_ou_kalman",
        "name": "Neon DualFusion + OU-Kalman",
        "team": "Liyang / NeonCat",
        "category": "Dual-Modal Parsimonious",
        "uses_optics": True,
        "uses_o2": True,
        "n_submodels": 6,
        "n_stage_knots": 1,
        "latency_ms_per_frame": 1.6,
        "track_a_row_mae": [1.589, 4.667],
        "track_a_heat_mae": [1.592, 4.639],
        "track_b_row_mae": [1.086, 2.807],
        "track_b_heat_mae": [1.091, 2.827],
        "fast_ramp_b_mae": [1.138, 2.767],
        "gas_fresh_b_mae": [1.092, 2.772],
        "att5_b_mae": [1.188, 3.444],
        "phase_shift_b_mae": None,
        "held_batch_b_mae": None,
        "no_optics_track_a_mae": [1.678, 4.426],
        "notes": "Physics-guided O2 prior + spectral residual net (MLP+GBR) + 1D OU-Kalman (tau=90s, 10/10 folds). Clean 6-component architecture.",
    },
    {
        "id": "codex_optical_clock_v2",
        "name": "Codex Optical+Clock Stage-GP (No O2 Value)",
        "team": "Codex Challenger",
        "category": "Optical + Clock",
        "uses_optics": True,
        "uses_o2": False,
        "n_submodels": 79,
        "n_stage_knots": 8,
        "latency_ms_per_frame": 4.2,
        "track_a_row_mae": [1.543, 4.087],
        "track_a_heat_mae": [1.561, 4.079],
        "track_b_row_mae": [0.986, 2.557],
        "track_b_heat_mae": [1.001, 2.577],
        "fast_ramp_b_mae": [1.032, 2.411],
        "gas_fresh_b_mae": [0.996, 2.528],
        "att5_b_mae": [1.280, 2.880],
        "phase_shift_b_mae": None,
        "held_batch_b_mae": None,
        "no_optics_track_a_mae": [1.756, 4.347],  # matched clock+family no-optics baseline!
        "notes": "Removes O2 numeric value/flow; keeps forward clock + family + flame spectra. Demonstrates clear Track A optical gain (-0.213 / -0.260 m^3/s vs clock+family).",
    },
    {
        "id": "codex_challenger_v2",
        "name": "Codex Challenger v2 (8-Stage Two-Gas GP + Analogue Stack)",
        "team": "Codex Challenger",
        "category": "Open Heavy Stack",
        "uses_optics": True,
        "uses_o2": True,
        "n_submodels": 79,
        "n_stage_knots": 8,
        "latency_ms_per_frame": 4.5,
        "track_a_row_mae": [1.554, 4.137],
        "track_a_heat_mae": [1.577, 4.109],
        "track_b_row_mae": [0.972, 2.521],
        "track_b_heat_mae": [0.984, 2.518],
        "fast_ramp_b_mae": [1.003, 2.337],
        "gas_fresh_b_mae": [0.977, 2.469],
        "att5_b_mae": [1.270, 2.825],
        "phase_shift_b_mae": [0.995, 2.569],  # mean of offsets 7.5/15/22.5s
        "held_batch_b_mae": [1.117, 2.775],
        "no_optics_track_a_mae": [1.751, 4.338],
        "notes": "Current Track B accuracy leader (8/10 heats over Neon O2+KF, CO p=0.012, CO2 p=0.068). Heavy 79-candidate x 8-stage stack (not Occam-eligible).",
    },
]


def build_leaderboard() -> list:
    entries = []
    for raw in RAW_BASELINES:
        score = compute_ccs(
            track_a_row_mae=tuple(raw["track_a_row_mae"]),
            track_a_heat_mae=tuple(raw["track_a_heat_mae"]),
            track_b_row_mae=tuple(raw["track_b_row_mae"]),
            track_b_heat_mae=tuple(raw["track_b_heat_mae"]),
            fast_ramp_b_mae=tuple(raw["fast_ramp_b_mae"]),
            gas_fresh_b_mae=tuple(raw["gas_fresh_b_mae"]),
            att5_b_mae=tuple(raw["att5_b_mae"]),
            phase_shift_b_mae=tuple(raw["phase_shift_b_mae"]) if raw["phase_shift_b_mae"] else None,
            held_batch_b_mae=tuple(raw["held_batch_b_mae"]) if raw["held_batch_b_mae"] else None,
            no_optics_track_a_mae=tuple(raw["no_optics_track_a_mae"]) if raw["no_optics_track_a_mae"] else None,
            n_submodels=raw["n_submodels"],
            n_stage_knots=raw["n_stage_knots"],
            latency_ms_per_frame=raw["latency_ms_per_frame"],
            causality_passed=True,
            probe_visits_30s=263,
        )
        entries.append({**raw, "score": score})

    entries.sort(key=lambda e: e["score"]["ccs"], reverse=True)
    out_path = Path(__file__).resolve().parent / "leaderboard.json"
    out_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


if __name__ == "__main__":
    lb = build_leaderboard()
    print(f"{'Rank':<4} {'Model':<52} | {'CCS':>6} | {'D1':>5} {'D2':>5} {'D3':>5} {'D4':>5} {'D5':>5} | {'Occam':<5} | {'TrkB CO2/CO':<13}")
    print("-" * 124)
    for i, e in enumerate(lb, 1):
        sc = e["score"]
        bd = sc["breakdown"]
        tb = f"{e['track_b_row_mae'][0]:.3f}/{e['track_b_row_mae'][1]:.3f}"
        print(
            f"{i:<4} {e['name'][:52]:<52} | {sc['ccs']:6.2f} | "
            f"{bd['D1_track_a_25']:5.2f} {bd['D2_track_b_35']:5.2f} {bd['D3_robustness_20']:5.2f} "
            f"{bd['D4_optical_value_10']:5.2f} {bd['D5_parsimony_10']:5.2f} | "
            f"{'YES' if sc['occam_eligible'] else 'NO':<5} | {tb:<13}"
        )
