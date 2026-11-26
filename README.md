# BOF Dual-Modal Real-Time Flue-Gas Prediction Benchmark

[![CI](https://github.com/Liyang1145/bof-dualmodal-gas-benchmark/actions/workflows/validate_benchmark.yml/badge.svg)](https://github.com/Liyang1145/bof-dualmodal-gas-benchmark/actions/workflows/validate_benchmark.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Benchmark Version](https://img.shields.io/badge/Benchmark-v1.0.0-00776e.svg)](SCORING_STANDARD.md)

> **Open 10-Heat Leave-One-Heat-Out (10-LOHO) Challenge & Anti-Leakage Scoring Standard**  
> **转炉炼钢双模态实时烟气预测公开挑战基准与防泄露打分标准**

Can your model predict $\text{CO}_2$ and $\text{CO}$ instantaneous flue-gas flow rates ($\text{m}^3/\text{s}$) **30 seconds ahead** in a real Basic Oxygen Furnace (BOF) converter — using strictly causal flame spectra, cumulative oxygen consumption, and at most **1 probe measurement every 30 seconds** (`~51.7×` fewer analyzer reads) — **without overfitting 10 heats or piling up 80 stacked black boxes**?

---

## 🎯 Why This Benchmark Exists / 设立本挑战赛的初衷

Real industrial converter datasets (10 heats, `13,589` raw rows, `2,043` aligned spectral wavelengths `340.886–1,023.303 nm`) expose every classic pitfall of time-series ML:
1. **Severe non-uniform drop-frame compression** (e.g., Heat 5 `6C02057` spans `~810 s` physical blow time inside `775` nominal rows);
2. **Domain shift across two converter-spectrometer units** (`6B` Heats 1–4 vs `6C` Heats 5–10);
3. **Hidden lookahead traps** (offline spectral smoothing, retrospective clocks, or unscheduled analyzer rows silently leaking future gas);
4. **The Occam's Razor dilemma**: heavily stacked 79-candidate × 8-stage ensembles can shave `~0.09 m³/s` off a 3-parameter Kalman filter — at 10×+ complexity cost and fragile statistical significance across 10 heats.

This repository defines a **cheat-proof, 4-gate zero-leakage, 100-point Comprehensive Challenge Score (CCS)** that rewards **Accuracy + Robustness + Verified Optical Gain + Occam Parsimony**.

---

## 🏆 Official Leaderboard (v1.0.0 · 10-Heat LOHO · `forward` Clock · $\tau = 30\text{ s}$ · `12,921` Valid Rows)

> All units are **`m³/s`** (instantaneous volumetric flow rate per Problem B p.3).  
> Anchor (`nMAE = 1.000`): `HoldLast (30 s)` = `2.317 / 4.833 m³/s`. Full scoring math in [SCORING_STANDARD.md](SCORING_STANDARD.md).

### 1. Overall Comprehensive Challenge Score (`CCS / 100`)

| Rank | Model | Team | Track A No-Probe<br>CO₂ / CO MAE | Track B 30 s Probe<br>CO₂ / CO MAE | D1<br>(/25) | D2<br>(/35) | D3<br>(/20) | D4 Opt<br>(/10) | D5 Occam<br>(/10) | **CCS<br>(/100)** | Occam Crown? |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Codex Challenger v2** *(8-Stage Two-Gas GP + Analogue)* | Codex Challenger | `1.554 / 4.137` | **`0.972 / 2.521`** | 15.56 | **26.41** | **15.06** | 5.28 | 0.00 | **62.31** | ❌ (`C_eff=632`) |
| 🥈 | **Codex Optical+Clock Stage-GP** *(No O₂ Value)* | Codex Challenger | **`1.543 / 4.087`** | `0.986 / 2.557` | **15.81** | 26.00 | 13.81 | **6.07** | 0.00 | **61.69** | ❌ (`C_eff=632`) |
| 🥉 | **Neon O₂_Curve + OU-Kalman** *(2-Component Lean)* | Liyang / NeonCat | `1.678 / 4.426` | `1.068 / 2.768` | 13.52 | 24.04 | 13.58 | 0.00 | **10.00** | **61.14** | 👑 **YES (`C_eff=2`)** |
| 4 | **Neon DualFusion + OU-Kalman** *(O₂ + Spectral ResNet)* | Liyang / NeonCat | `1.589 / 4.667` | `1.086 / 2.807` | 13.41 | 23.68 | 12.65 | 0.00 | 8.65 | **58.39** | ✅ **YES (`C_eff=6`)** |
| 5 | **Neon SpecEnsemble** *(Pure Optical, Zero O₂/Clock)* | Liyang / NeonCat | `2.028 / 5.703` | `1.486 / 3.632` | 6.65 | 15.39 | 9.40 | 0.00 | 9.46 | **40.89** | ✅ **YES (`C_eff=4`)** |
| — | *HoldLast (30 s Naive Probe Hold Anchor)* | *Anchor* | `3.784 / 11.157` | `2.317 / 4.833` | 0.00 | 0.01 | 0.24 | 0.00 | 10.00 | *10.25* | *Anchor* |

### 2. 🎯 Open Challenge Targets — How to Break **75+ / 100**!

Notice the massive open headroom left by BOTH founding baselines:
- **Beat `Codex Challenger v2` (`62.31`)**: Achieve Track B **≤ `0.95 / 2.45 m³/s`** with a **clean, interpretable ≤ 10-component architecture** (reclaiming the `+10` Occam points!) + **genuine Track A optical gain** (`D4 ≥ 8/10`) → scores **`75–82+ / 100`**!
- **Take the 👑 Occam Engineering Crown (`C_eff ≤ 10`, CPU `< 10 ms/frame`)**: Beat `Neon O2_Curve + OU-Kalman` (`61.14`, Track B `1.068 / 2.768 m³/s`, exact OU `1.070 / 2.776`) using a parsimonious model (e.g., compact 2-gas empirical GP + clean physics-spectral residual with ≤ 5 components!).
- **Take the 🔥 Pure-Optical Crown (Zero O₂ numeric input)**: Beat `Neon SpecEnsemble` (`2.028 / 5.703` no-probe, `1.486 / 3.632` 30 s) or `Codex Optical+Clock` (`1.543 / 4.087` no-probe) with a parsimonious optical model!

---

## 🔒 4 Hard Zero-Leakage Qualification Gates (PASS/FAIL)

Every challenger MUST pass `benchmark/verify_causality.py` before scoring (failing any gate = automatic `DQ`):

| Gate | Automated Test | Pass Condition |
| :---: | :--- | :--- |
| **G1** | **Prefix Truncation Invariance** — truncate test heat at arbitrary step `cut` (`seq=193`, `seq=683`) | `max \|pred_full[:cut] - pred_trunc\| ≤ 1e-10` and `clock_err == 0.0` |
| **G2** | **Future Flue-Gas Corruption** — overwrite `gas[cut:] = 999.0` | Track A diff `== 0.0` everywhere; Track B diff `== 0.0` on `[:cut]` |
| **G3** | **Unscheduled Gas Masking** — replace all non-30s-probe gas rows with `NaN` | Exact `0.0` diff & total 10-heat probe reads **`≤ 263`** |
| **G4** | **Real-Time CPU Deployability** | CPU inference latency **`≤ 50.0 ms/frame`** (Occam Crown: `≤ 10.0 ms/frame`) |

---

## 🚀 Quickstart / 快速上手

```bash
git clone https://github.com/Liyang1145/bof-dualmodal-gas-benchmark.git
cd bof-dualmodal-gas-benchmark
pip install -r requirements.txt

# 1. Run unit tests (verifies forward clock invariance, scoring math, and 3 cheat-detectors!)
python -m unittest tests.test_benchmark -v

# 2. Run self-contained synthetic demo scorer
python -m benchmark.score_submission --demo

# 3. Reproduce the official leaderboard from scratch
python baselines/reference_metrics_audit.py

# 4. Score your own 10-heat LOHO predictions CSV + metadata JSON
python -m benchmark.score_submission --pred my_predictions.csv --meta my_meta.json --out scorecard.json
```

---

## 📦 Dataset Policy / 数据获取说明

Raw 2026 APMCM Problem B `.xlsb` files are **not redistributed** in this public repository. Challengers should obtain the official `Data.7z` archive and the official `2026-11-26` revised Attachment 1 (`6B03205`) directly from the competition organizers and verify integrity against [baselines/data_manifest.json](baselines/data_manifest.json):
- `Data.7z` SHA-256: `d2082e06efdb3ef320b07b33637f11b51c2822f73c8dad04cfc53693684fe5f4`
- Revised Attachment 1 (`6B03205`) SHA-256: `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c`

---

## 📬 How to Submit Your Challenge Entry / 如何提交挑战

Read [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md) and [SCORING_STANDARD.md](SCORING_STANDARD.md), verify your predictor with `audit_predictor_causality`, score your standardized 10-heat predictions with `benchmark.score_submission`, and open a **Pull Request** or **Issue** using the [Leaderboard Submission Template](.github/ISSUE_TEMPLATE/submission.md).
