# Official Scoring Standard & Benchmark Protocol (v1.0.0)

> **BOF Dual-Modal Real-Time Flue-Gas Prediction Challenge**  
> **转炉炼钢双模态实时烟气预测公开挑战打分标准（完整数学规范）**

---

## 1. Benchmark Definition & Fixed Protocol

- **Dataset**: All 10 BOF heats (`6B`: Heats 1–4 including official `2026-11-26` revised Attachment 1 `6B03205`; `6C`: Heats 5–10), totaling **`13,589`** raw rows.
- **Units**: Instantaneous volumetric flue-gas flow rate **`m³/s`** for both $\text{CO}_2$ and $\text{CO}$, and cumulative oxygen consumption **`m³`** for $\text{O}_2$ (strictly matching Problem B p.3).
- **Unified Spectral Grid**: `2,043` wavelength points (`340.886–1,023.303 nm`, `w_6c[4:]`). Group `6C` uses zero wavelength interpolation after pure-spatial repair of fixed UV hot pixel `383.293 nm` (0-based idx `118`); Group `6B` uses monotone shape-preserving `PchipInterpolator(..., extrapolate=False)` clipped to `[0, 65535]`, with explicit saturation masks.
- **Primary Physical Clock & Target Alignment**: Strictly causal 1 Hz oxygen pulse clock (`benchmark/clock.py:forward_pulse_clock`), lead horizon $\tau = 30\text{ s}$, gap filter `max_target_gap = 2.0 s`, yielding **`12,921`** exact valid evaluation rows across all 10 heats.
- **Evaluation Protocol**: **Outer 10-Fold Leave-One-Heat-Out (10-LOHO)**. For test heat $h \in \{1,\dots,10\}$, ALL feature scalers, priors, empirical covariance matrices, ensemble weights, and filter hyperparameters MUST be fitted exclusively on $\{1,\dots,10\} \setminus \{h\}$ (using nested inner heat-grouped CV).

---

## 2. Four Mandatory Qualification Gates (PASS / FAIL)

Failure on **any** gate results in automatic disqualification (`qualified = false`, `CCS = 0.0`):

1. **Gate G1 — Prefix Truncation Invariance**:  
   Truncating any test heat to rows `0..cut-1` (`cut = 193` on Att 6, `cut = 683` on Att 10) must yield identical clock timestamps (`max_clock_err == 0.0`) and identical predictions (`max |pred_full[:cut] - pred_trunc| <= 1e-10`). Offline bidirectional smoothing (e.g., Savitzky-Golay, whole-heat B-splines, centered clocks) is strictly forbidden at inference time.
2. **Gate G2 — Future Flue-Gas Corruption Invariance**:  
   Overwriting `gas[cut:] = 999.0` must produce `0.0` change across the entire Track A prediction and `0.0` change on `[:cut]` for Track B.
3. **Gate G3 — Probe Budget & Unscheduled Gas Masking**:  
   - **Track A (Pure Real-Time)**: Replacing ALL test-heat gas rows with `NaN` must produce `0.0` change.
   - **Track B (30 s Sparse Probe)**: Scheduled probe rows are defined deterministically by `scheduled_probe_rows(t, period_s=30.0, offset_s=0.0)` — **at most `263` probe reads** across all 10 heats (`13,589 / 263 ≈ 51.7×` reduction in planned reads). Replacing all unscheduled gas rows with `NaN` must produce `0.0` change, and every prediction at time $t_i$ may only consume scheduled probe readings from $t_r < t_i$.
4. **Gate G4 — Real-Time CPU Latency**:  
   Single-core/standard CPU inference must average **`<= 50.0 ms/frame`** (well within the 500 ms nominal industrial sampling step).

---

## 3. Scale-Normalized Dual-Gas Error (`nMAE`)

Because $\text{CO}_2$ (`0–25 m³/s`) and $\text{CO}$ (`0–64 m³/s`) operate on different physical scales, both gases are normalized against the universal 30 s naive `HoldLast` baseline on the primary `12,921`-row benchmark:

$$\text{Ref}_{\text{CO}_2} = 2.317\text{ m}^3/\text{s}, \qquad \text{Ref}_{\text{CO}} = 4.833\text{ m}^3/\text{s}$$

$$\text{nMAE}(S) = \frac{1}{2}\left(\frac{\text{MAE}_{\text{CO}_2}(S)}{\text{Ref}_{\text{CO}_2}} + \frac{\text{MAE}_{\text{CO}}(S)}{\text{Ref}_{\text{CO}}}\right)$$

- `HoldLast (30 s)` yields **`nMAE = 1.000`**; cutting error by 50% on both gases yields **`0.500`**.
- For primary Track A and Track B scores, we use the **Balanced nMAE**:
  $$\text{nMAE}_{\text{bal}} = 0.5\,\text{nMAE}_{\text{row-weighted}} + 0.5\,\text{nMAE}_{\text{10-heat-equal}}$$
  so that short drop-frame Attachment 5 (`622` valid rows) carries equal weight with full-length heats (`~1,400` rows).

---

## 4. The 100-Point Comprehensive Challenge Score (`CCS`)

$$\text{CCS} = D_1 + D_2 + D_3 + D_4 + D_5 \;\in\; [0, 100]$$

### Dimension D1 — Track A Pure Real-Time Accuracy (Max **25 pts**)
$$D_1 = 25 \cdot \operatorname{clip}_{[0,1]}\!\left(1 - \frac{\text{nMAE}_{\text{bal}, A} - 0.50}{0.70}\right)$$
- `nMAE_A >= 1.20` → `0 pts`; `nMAE_A = 0.50` → full `25 pts`.

### Dimension D2 — Track B 30 s Sparse-Probe Closed-Loop Accuracy (Max **35 pts**)
$$D_2 = 35 \cdot \operatorname{clip}_{[0,1]}\!\left(1 - \frac{\text{nMAE}_{\text{bal}, B} - 0.30}{0.70}\right)$$
- `nMAE_B = 1.00` (`HoldLast 30 s`) → `0 pts`; `nMAE_B = 0.30` (theoretical near-noise floor `~0.70 / 1.45 m³/s`) → full `35 pts`.

### Dimension D3 — Hard-Regime & Shift Robustness (Max **20 pts** = 4 × 5 pts)
Prevents models from gaming frozen gas plateaus, phase=0 luck, or adjacent heat memorization:
1. **`fast_ramp` (5 pts)**: Top 25% rapid transition rows (`3,142` rows): $5 \cdot \operatorname{clip}(1 - (\text{nMAE}_{\text{fast}} - 0.30)/0.85)$
2. **`gas_fresh` (5 pts)**: Non-held analyzer update rows (`5,896` rows): $5 \cdot \operatorname{clip}(1 - (\text{nMAE}_{\text{fresh}} - 0.30)/0.75)$
3. **Attachment 5 Drop-Frame Stress Test (5 pts)** (`622` valid rows): $5 \cdot \operatorname{clip}(1 - (\text{nMAE}_{\text{Att5}} - 0.35)/0.70)$
4. **Probe Phase-Shift & Held-Batch Generalization (5 pts)**: Average normalized score across:
   - Mean 30 s MAE over shifted probe start phases `offset ∈ {7.5, 15.0, 22.5} s`;
   - Contiguous batch holdout (leaving out `{1,2}`, `{3,4}`, `{5,6,7,8}`, `{9,10}` together).
   *(If a submission omits phase/batch diagnostics, this 5-pt sub-score is capped conservatively at `70%` of the model's `D2` ratio.)*

### Dimension D4 — Verified Optical Contribution (Max **10 pts**)
To distinguish genuine flame-spectrum modeling from pure blow-progress lookup, challengers may submit a **matched no-optics ablation** (identical model architecture retrained with all spectral inputs removed):
$$\Delta_{\text{opt}} = \text{nMAE}_{\text{row}, A}(\text{No-Optics Ablation}) - \text{nMAE}_{\text{row}, A}(\text{With Optics})$$
$$D_4 = 10 \cdot \operatorname{clip}_{[0,1]}\!\left(\frac{\Delta_{\text{opt}}}{0.12}\right)$$
- Genuine optical gain of `0.12` nMAE (roughly `-0.28 m³/s` CO₂ & `-0.58 m³/s` CO over the matched no-optics model) earns the full `10 pts`.
- Models that omit the matched ablation or show `Δ_opt <= 0` receive `0 pts` on D4 (completely transparent, zero guesswork).

### Dimension D5 — Occam Parsimony & Real-Time Efficiency (Max **10 pts**)
Inspired by real industrial deployment constraints and anti-overfitting discipline on 10 heats:
Let the **Effective Structural Complexity** be:
$$C_{\text{eff}} = N_{\text{submodels}} \times N_{\text{stage\_knots}}$$
where:
- $N_{\text{submodels}}$ = count of distinct base predictors / candidate filters / analogue trajectories entering the final meta-learner (e.g., `O2_Curve + 1D OU-Kalman` → `2`; 4-model `SpecEnsemble` → `4`; 79-candidate stack → `79`);
- $N_{\text{stage\_knots}}$ = number of separate progress knots with independently fitted meta-stacking weights (global weights → `1`; 8-knot staged stacking → `8`).

$$D_5 = 10 \cdot \operatorname{clip}_{[0,1]}\!\left(1 - \frac{\log_2(1 + C_{\text{eff}}) - 2.0}{6.0}\right) \cdot \mathbb{I}[\text{latency} \le 50\text{ ms/frame}]$$

- **`C_eff <= 3`** (1–3 clean components) → **`10.00 / 10 pts`**
- **`C_eff = 6`** (e.g., `DualFusion + OU-Kalman`) → **`8.65 / 10 pts`**
- **`C_eff = 10`** → **`7.57 / 10 pts`**
- **`C_eff >= 255`** (e.g., `79 × 8 = 632`) → **`0.00 / 10 pts`**

### 👑 Occam Engineering Crown Eligibility
A model qualifies for the **Occam Engineering Crown** if and only if:
1. All 4 Causality Gates pass (`G1–G4 = PASS`);
2. $C_{\text{eff}} \le 10$;
3. CPU latency $\le 10.0\text{ ms/frame}$.

---

## 5. Statistical Significance Reporting (Anti-Overclaiming Rule)

Because there are only **10 independent heats**, pooled row-level p-values are invalid (rows within a heat are strongly autocorrelated). Every leaderboard challenge claim MUST report **heat-level paired inference** (`benchmark/metrics.py:paired_heat_test`) against the official reference baseline (`Neon O2_Curve + Exact OU-Kalman`):
- **Equal-heat mean MAE gain** (`baseline - candidate`);
- **Win / Tie / Loss heat count** out of 10 heats;
- **20,000-resample cluster bootstrap 95% CI** (resampling whole heats);
- **Exact $2^{10} = 1,024$ two-sided paired sign-flip permutation p-value**.

Words like *"statistically significant"* may only be used when two-sided `sign_flip_p < 0.05` on independent heats.

---

## 6. Recommended Exact Continuous-Time OU-Kalman Formulation

If implementing a continuous-time mean-reverting bias filter (Ornstein-Uhlenbeck process), use the **exact SDE variance integral** (Särkkä & Solin, *Applied Stochastic Differential Equations*, Example 6.2) rather than the first-order Euler approximation $q\Delta t$:

$$\phi(\Delta t) = e^{-\Delta t / \tau_{\text{mem}}}, \qquad Q(\Delta t) = \frac{q\,\tau_{\text{mem}}}{2}\left(1 - e^{-2\Delta t / \tau_{\text{mem}}}\right)$$

A reference implementation passing all 4 causality gates is provided in [templates/baseline_predictor.py](templates/baseline_predictor.py).
