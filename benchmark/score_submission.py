"""CLI Scorer for the BOF Dual-Modal Real-Time Flue-Gas Prediction Benchmark.

Usage:
    python -m benchmark.score_submission --pred path/to/predictions.csv --meta path/to/meta.json
    python -m benchmark.score_submission --demo
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from .metrics import compute_ccs, paired_heat_test, regression_metrics_1d

# Official Neon O2_Curve + Exact OU-Kalman per-heat 30 s MAE reference (Heats 1..10, m^3/s)
REF_NEON_O2_KF30_CO2 = [1.684, 1.441, 0.962, 0.962, 1.314, 0.661, 1.049, 0.851, 0.826, 1.043]
REF_NEON_O2_KF30_CO = [3.984, 2.831, 2.645, 2.682, 3.444, 1.829, 2.763, 2.128, 2.191, 3.424]


REQUIRED_COLS = {
    "heat",
    "source_row",
    "target_seq",
    "target_gas_fresh",
    "target_long_hold",
    "target_fast_ramp",
    "true_CO2",
    "true_CO",
    "pred_no_probe_CO2",
    "pred_no_probe_CO",
    "pred_probe30_CO2",
    "pred_probe30_CO",
}


def load_prediction_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty prediction CSV: {path}")
    missing = REQUIRED_COLS - set(rows[0].keys())
    if missing:
        raise ValueError(f"Prediction CSV missing required columns: {sorted(missing)}")
    return rows


def score_prediction_rows(rows: List[dict], meta: Dict[str, object]) -> Dict[str, object]:
    """Compute full subset metrics, paired heat test, and 100-point CCS from standardized prediction rows."""
    heats = sorted({int(r["heat"]) for r in rows})
    by_heat: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        by_heat[int(r["heat"])].append(r)

    def eval_subset(col_co2: str, col_co: str, pred_filter) -> Tuple[Tuple[float, float], Tuple[float, float], Dict[str, float]]:
        p0, y0, p1, y1 = [], [], [], []
        h_mae0, h_mae1 = [], []
        for h in heats:
            rs = [r for r in by_heat[h] if pred_filter(r)]
            if not rs:
                continue
            a0 = np.array([float(r[col_co2]) for r in rs])
            b0 = np.array([float(r["true_CO2"]) for r in rs])
            a1 = np.array([float(r[col_co]) for r in rs])
            b1 = np.array([float(r["true_CO"]) for r in rs])
            p0.append(a0); y0.append(b0); p1.append(a1); y1.append(b1)
            h_mae0.append(regression_metrics_1d(a0, b0)["mae"])
            h_mae1.append(regression_metrics_1d(a1, b1)["mae"])
        m0 = regression_metrics_1d(np.concatenate(p0), np.concatenate(y0))
        m1 = regression_metrics_1d(np.concatenate(p1), np.concatenate(y1))
        return (m0["mae"], m1["mae"]), (float(np.mean(h_mae0)), float(np.mean(h_mae1))), {
            "n_rows": m0["n"],
            "co2_mae": round(m0["mae"], 4),
            "co2_rmse": round(m0["rmse"], 4),
            "co2_r2": round(m0["r2"], 4),
            "co_mae": round(m1["mae"], 4),
            "co_rmse": round(m1["rmse"], 4),
            "co_r2": round(m1["r2"], 4),
            "co2_heat_mean": round(float(np.mean(h_mae0)), 4),
            "co_heat_mean": round(float(np.mean(h_mae1)), 4),
        }

    a_row, a_heat, a_det = eval_subset("pred_no_probe_CO2", "pred_no_probe_CO", lambda r: True)
    b_row, b_heat, b_det = eval_subset("pred_probe30_CO2", "pred_probe30_CO", lambda r: True)
    fast_row, _, fast_det = eval_subset("pred_probe30_CO2", "pred_probe30_CO", lambda r: int(r["target_fast_ramp"]) == 1)
    fresh_row, _, fresh_det = eval_subset("pred_probe30_CO2", "pred_probe30_CO", lambda r: int(r["target_gas_fresh"]) == 1)
    _, _, nohold_det = eval_subset("pred_probe30_CO2", "pred_probe30_CO", lambda r: int(r["target_long_hold"]) == 0)

    att5_rows = by_heat.get(5, [])
    if att5_rows:
        m5_0 = regression_metrics_1d([float(r["pred_probe30_CO2"]) for r in att5_rows], [float(r["true_CO2"]) for r in att5_rows])
        m5_1 = regression_metrics_1d([float(r["pred_probe30_CO"]) for r in att5_rows], [float(r["true_CO"]) for r in att5_rows])
        att5_mae = (m5_0["mae"], m5_1["mae"])
    else:
        att5_mae = b_row

    # Per-heat Track B MAE + Paired sign-flip test vs official 10-heat baseline
    per_heat_b0, per_heat_b1 = [], []
    for h in heats:
        rs = by_heat[h]
        per_heat_b0.append(regression_metrics_1d([float(r["pred_probe30_CO2"]) for r in rs], [float(r["true_CO2"]) for r in rs])["mae"])
        per_heat_b1.append(regression_metrics_1d([float(r["pred_probe30_CO"]) for r in rs], [float(r["true_CO"]) for r in rs])["mae"])

    paired = None
    if heats == list(range(1, 11)):
        paired = {
            "vs_reference": "Neon O2_Curve + Exact OU-Kalman (1.070 / 2.776 m^3/s)",
            "CO2": paired_heat_test(REF_NEON_O2_KF30_CO2, per_heat_b0),
            "CO": paired_heat_test(REF_NEON_O2_KF30_CO, per_heat_b1),
        }

    def _opt_pair(key: str):
        v = meta.get(key)
        return (float(v[0]), float(v[1])) if isinstance(v, list) and len(v) == 2 else None

    ccs_res = compute_ccs(
        track_a_row_mae=a_row,
        track_a_heat_mae=a_heat,
        track_b_row_mae=b_row,
        track_b_heat_mae=b_heat,
        fast_ramp_b_mae=fast_row,
        gas_fresh_b_mae=fresh_row,
        att5_b_mae=att5_mae,
        phase_shift_b_mae=_opt_pair("phase_shift_30s_mae"),
        held_batch_b_mae=_opt_pair("held_batch_30s_mae"),
        no_optics_track_a_mae=_opt_pair("no_optics_track_a_mae"),
        n_submodels=int(meta.get("n_submodels", 1)),
        n_stage_knots=int(meta.get("n_stage_knots", 1)),
        latency_ms_per_frame=float(meta.get("latency_ms_per_frame", 1.0)),
        causality_passed=bool(meta.get("causality_passed", True)),
        probe_visits_30s=int(meta.get("probe_visits_30s", 263)),
    )

    return {
        "model_name": meta.get("model_name", "Unnamed Challenger"),
        "author": meta.get("author", "Anonymous"),
        "heats_evaluated": len(heats),
        "score": ccs_res,
        "metrics": {
            "track_a_no_probe": a_det,
            "track_b_probe30": b_det,
            "fast_ramp_probe30": fast_det,
            "gas_fresh_probe30": fresh_det,
            "no_long_hold_probe30": nohold_det,
            "att5_drop_frame_probe30": {"co2_mae": round(att5_mae[0], 4), "co_mae": round(att5_mae[1], 4)},
        },
        "paired_test_vs_baseline": paired,
    }


def run_demo() -> Dict[str, object]:
    """Generate a tiny synthetic 10-heat evaluation to verify the scoring pipeline end-to-end."""
    rng = np.random.default_rng(42)
    rows: List[dict] = []
    for h in range(1, 11):
        for i in range(1, 121):
            t_frac = i / 120.0
            true_co2 = max(0.1, 18.0 * np.sin(np.pi * t_frac) + rng.normal(0, 0.4))
            true_co = max(0.1, 45.0 * (t_frac ** 1.2) * (1.0 - 0.35 * t_frac) + rng.normal(0, 0.9))
            rows.append({
                "heat": h,
                "source_row": i,
                "target_seq": i + 30,
                "target_gas_fresh": int(i % 2 == 0),
                "target_long_hold": int(h == 10 and 50 <= i <= 60),
                "target_fast_ramp": int(i <= 30 or i >= 95),
                "true_CO2": round(true_co2, 4),
                "true_CO": round(true_co, 4),
                "pred_no_probe_CO2": round(max(0.0, true_co2 + rng.normal(0, 1.7)), 4),
                "pred_no_probe_CO": round(max(0.0, true_co + rng.normal(0, 4.3)), 4),
                "pred_probe30_CO2": round(max(0.0, true_co2 + rng.normal(0, 1.1)), 4),
                "pred_probe30_CO": round(max(0.0, true_co + rng.normal(0, 2.7)), 4),
            })
    meta = {
        "model_name": "Synthetic Demo Model",
        "author": "Benchmark CI",
        "n_submodels": 3,
        "n_stage_knots": 1,
        "latency_ms_per_frame": 0.4,
        "causality_passed": True,
        "probe_visits_30s": 263,
        "no_optics_track_a_mae": [1.75, 4.45],
    }
    return score_prediction_rows(rows, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a BOF Dual-Modal Flue-Gas Benchmark submission.")
    ap.add_argument("--pred", type=Path, help="Path to standardized 10-heat predictions CSV.")
    ap.add_argument("--meta", type=Path, help="Path to submission metadata JSON.")
    ap.add_argument("--out", type=Path, help="Optional output path for scorecard JSON.")
    ap.add_argument("--demo", action="store_true", help="Run self-contained synthetic demo verification.")
    args = ap.parse_args()

    if args.demo:
        res = run_demo()
    else:
        if not args.pred or not args.meta:
            ap.error("Provide --pred and --meta, or use --demo.")
        rows = load_prediction_csv(args.pred)
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        res = score_prediction_rows(rows, meta)

    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
