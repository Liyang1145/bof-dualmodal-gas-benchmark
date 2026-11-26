---
name: Leaderboard Challenge Submission
about: Submit a verified 10-heat LOHO entry to the BOF Dual-Modal Flue-Gas Benchmark
title: "[Submission] <Model Name> — CCS <Score> | Track B <CO2>/<CO>"
labels: ["submission"]
---

### Model Information
- **Model Name**:
- **Author / Team**:
- **Code / Reproducibility URL**:
- **Category**: (Pure Optical / Process-Only / Dual-Modal Parsimonious / Open Stack)
- **Effective Complexity (`n_submodels × n_stage_knots`)**:
- **CPU Inference Latency (ms/frame)**:

### 4 Zero-Leakage Gates (`benchmark/verify_causality.py`)
- [ ] **G1**: Prefix truncation invariance (`max_err <= 1e-10`)
- [ ] **G2**: Future flue-gas corruption invariance (`max_err <= 1e-10`)
- [ ] **G3**: Unscheduled gas masking invariance & `probe_visits_30s <= 263`
- [ ] **G4**: CPU latency `<= 50 ms/frame`

### Scorecard JSON (`python -m benchmark.score_submission`)
```json
// Paste full JSON output from benchmark.score_submission here
```

### Architecture & Key Insights
Briefly explain your optical features, delay handling, feedback filter, and paired per-heat comparison vs `Neon O2_Curve + OU-Kalman`.
