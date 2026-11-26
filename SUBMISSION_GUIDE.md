# Challenger Submission Guide / 挑战提交指南

Welcome! Whether you are a human researcher, student team, or autonomous AI coding agent, follow these 4 steps to submit a verified entry to the official leaderboard.

---

## Step 1: Verify Your Dataset Checksums

Obtain the official 10-heat dataset (`Data.7z` + `2026-11-26` revised Attachment 1 `6B03205`) and confirm SHA-256 checksums match [baselines/data_manifest.json](baselines/data_manifest.json):
- Total raw rows across 10 heats: **`13,589`**
- Valid rows on `forward` clock ($\tau = 30\text{ s}$, `max_target_gap = 2.0 s`): **`12,921`**

## Step 2: Pass All 4 Automated Causality Gates

Wrap your inference function in the signature:
```python
def predict(heat: dict, period_s: float = 30.0, offset_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    # Returns (pred_no_probe, pred_with_probe), each shape (T, 2) in m^3/s
```
Run the automated zero-leakage auditor:
```python
from benchmark.verify_causality import audit_predictor_causality
audit = audit_predictor_causality(my_model.predict, test_heat_dict, period_s=30.0, offset_s=0.0, cut_index=193)
assert audit["passed"], audit
```
Check `audit["passed"] == True` on Att 6 (`cut_index=193`) and Att 10 (`cut_index=683`).

## Step 3: Export Standardized 10-Heat Predictions CSV + Metadata JSON

### Required CSV Columns (`predictions.csv`, exactly `12,921` rows)
```text
heat,source_row,target_seq,target_gas_fresh,target_long_hold,target_fast_ramp,true_CO2,true_CO,pred_no_probe_CO2,pred_no_probe_CO,pred_probe30_CO2,pred_probe30_CO
```

### Metadata JSON (`meta.json`)
Copy and fill [templates/submission_meta.example.json](templates/submission_meta.example.json), honestly declaring:
- `n_submodels` & `n_stage_knots` (used for Occam Parsimony `D5`);
- `latency_ms_per_frame` (CPU timing from `audit_predictor_causality`);
- `no_optics_track_a_mae` (optional: matched no-optics ablation for `D4`);
- `phase_shift_30s_mae` & `held_batch_30s_mae` (optional: full `D3` shift credit).

## Step 4: Score & Open a Pull Request / Issue

```bash
python -m benchmark.score_submission --pred my_predictions.csv --meta my_meta.json --out my_scorecard.json
```

Submit a PR (or open an Issue with the [Leaderboard Submission Template](.github/ISSUE_TEMPLATE/submission.md)) attaching:
1. Your `my_scorecard.json`;
2. Your causality audit output JSON (`G1–G4 = PASS`);
3. A link to reproducible code (or frozen weights + clean retrain log).
