"""Unit tests verifying forward clock prefix invariance, scoring math, and cheat-detection gates."""
from __future__ import annotations

import unittest
import numpy as np

from benchmark.clock import forward_pulse_clock, scheduled_probe_rows
from benchmark.metrics import REF_CO, REF_CO2, compute_ccs, nmae, paired_heat_test
from benchmark.score_submission import run_demo
from benchmark.verify_causality import audit_predictor_causality
from templates.baseline_predictor import MinimalCausalBaseline


def _make_synthetic_heat(n: int = 320, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    # Realistic 1 Hz stepped cumulative oxygen with occasional drop-frame multi-steps
    O = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if i % 2 == 0:
            rate = 2.38 if O[i - 1] < 140 else 4.72
            mult = 2 if (i % 34 == 0) else 1
            O[i] = O[i - 1] + rate * mult + rng.normal(0, 0.04)
        else:
            O[i] = O[i - 1]
    t = forward_pulse_clock(O)["t"]
    frac = np.linspace(0.0, 1.0, n)
    gas = np.column_stack([
        np.maximum(0.05, 19.0 * np.sin(np.pi * frac) + rng.normal(0, 0.25, n)),
        np.maximum(0.0, 46.0 * (frac ** 1.3) * (1.0 - 0.3 * frac) + rng.normal(0, 0.6, n)),
    ])
    X = np.maximum(0.0, 3000.0 + 12000.0 * np.sin(np.pi * frac)[:, None] + rng.normal(0, 300, (n, 16)))
    M = np.zeros((n, 4), dtype=np.float32)
    return {"t": t, "O": O, "X": X, "M": M, "gas": gas, "family": "6C"}


class BenchmarkTestSuite(unittest.TestCase):
    def test_forward_clock_strictly_prefix_invariant(self):
        h = _make_synthetic_heat(360)
        t_full = forward_pulse_clock(h["O"])["t"]
        for cut in (40, 120, 193, 280):
            t_cut = forward_pulse_clock(h["O"][:cut])["t"]
            self.assertEqual(float(np.max(np.abs(t_full[:cut] - t_cut))), 0.0)

    def test_valid_causal_baseline_passes_all_4_gates(self):
        h = _make_synthetic_heat(320)
        grid = np.linspace(0, h["O"][-1], 100)
        curve = np.column_stack([15.0 * np.sin(np.pi * np.linspace(0, 1, 100)), 35.0 * np.linspace(0, 1, 100)])
        model = MinimalCausalBaseline(grid, curve)
        res = audit_predictor_causality(model.predict, h, period_s=30.0, offset_s=0.0, cut_index=150)
        self.assertTrue(res["passed"], f"Expected causal baseline to pass: {res}")

    def test_future_spectrum_cheater_rejected_by_g1(self):
        h = _make_synthetic_heat(240)
        def leaky_spectrum_model(heat, period_s, offset_s):
            # Cheats by using whole-heat global mean of X (future leakage!)
            gmean = heat["X"].mean() * 1e-3
            p = np.full((len(heat["t"]), 2), gmean)
            return p, p
        res = audit_predictor_causality(leaky_spectrum_model, h, cut_index=100)
        self.assertFalse(res["passed"])
        self.assertFalse(res["gates"]["G1_prefix_invariance"]["passed"])

    def test_future_gas_cheater_rejected_by_g2(self):
        h = _make_synthetic_heat(240)
        def leaky_gas_model(heat, period_s, offset_s):
            n = len(heat["t"])
            a = np.ones((n, 2)) * 10.0
            # Cheats by looking 5 rows ahead in gas!
            b = np.roll(np.nan_to_num(heat["gas"], nan=10.0), -5, axis=0)
            return a, b
        res = audit_predictor_causality(leaky_gas_model, h, cut_index=100)
        self.assertFalse(res["passed"])
        self.assertFalse(res["gates"]["G2_future_gas_invariance"]["passed"])

    def test_unscheduled_gas_cheater_rejected_by_g3(self):
        h = _make_synthetic_heat(240)
        def unscheduled_cheater(heat, period_s, offset_s):
            n = len(heat["t"])
            a = np.ones((n, 2)) * 10.0
            # Cheats by reading previous row's gas even when NOT scheduled!
            g = np.nan_to_num(heat["gas"], nan=0.0)
            b = np.vstack([np.zeros((1, 2)), g[:-1]])
            return a, b
        res = audit_predictor_causality(unscheduled_cheater, h, cut_index=100)
        self.assertFalse(res["passed"])
        self.assertFalse(res["gates"]["G3_unscheduled_gas_masking"]["passed"])

    def test_scoring_anchors_and_parsimony_penalty(self):
        self.assertAlmostEqual(nmae(REF_CO2, REF_CO), 1.0, places=6)
        # Same accuracy, leaner model scores strictly higher on D5 Parsimony!
        lean = compute_ccs(
            track_a_row_mae=(1.58, 4.30), track_b_row_mae=(1.05, 2.70),
            fast_ramp_b_mae=(1.10, 2.65), gas_fresh_b_mae=(1.06, 2.68), att5_b_mae=(1.25, 3.20),
            no_optics_track_a_mae=(1.75, 4.40), n_submodels=3, n_stage_knots=1,
        )
        bloated = compute_ccs(
            track_a_row_mae=(1.58, 4.30), track_b_row_mae=(1.05, 2.70),
            fast_ramp_b_mae=(1.10, 2.65), gas_fresh_b_mae=(1.06, 2.68), att5_b_mae=(1.25, 3.20),
            no_optics_track_a_mae=(1.75, 4.40), n_submodels=80, n_stage_knots=8,
        )
        self.assertTrue(lean["occam_eligible"])
        self.assertFalse(bloated["occam_eligible"])
        self.assertGreater(lean["ccs"], bloated["ccs"])

    def test_paired_sign_flip_and_demo_cli(self):
        pt = paired_heat_test([2.0] * 10, [1.5] * 10)
        self.assertAlmostEqual(pt["mean_gain"], 0.5)
        self.assertEqual(pt["heats_better"], 10)
        self.assertLess(pt["sign_flip_p"], 0.005)

        demo = run_demo()
        self.assertTrue(demo["score"]["qualified"])
        self.assertGreater(demo["score"]["ccs"], 40.0)


if __name__ == "__main__":
    unittest.main()
