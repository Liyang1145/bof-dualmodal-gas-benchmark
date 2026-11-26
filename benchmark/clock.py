"""Official strictly-causal 1 Hz forward oxygen pulse clock, lag alignment, and evaluation subset masks.

Zero future lookahead: pulse_clock(O, version='forward') is strictly prefix-invariant
(truncating O[:cut] yields max |t_full[:cut] - t_cut| == 0.0).
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

DT_NOMINAL = 0.5
GASES: Tuple[str, ...] = ("CO2", "CO")
ALL_HEATS: Tuple[int, ...] = tuple(range(1, 11))
BATCH_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (1, 2),
    (3, 4),
    (5, 6, 7, 8),
    (9, 10),
)


def forward_pulse_clock(oxygen: np.ndarray, window: int = 11, period: float = 1.0) -> Dict[str, np.ndarray]:
    """Strictly causal 1 Hz oxygen-only pulse clock (never revises prior timestamps)."""
    oxygen = np.asarray(oxygen, dtype=np.float64)
    step = np.diff(oxygen, prepend=oxygen[0])
    if not np.isfinite(step).all() or np.any(step < -1e-8):
        raise ValueError("Expected finite, non-decreasing cumulative oxygen.")
    ix = np.flatnonzero(step > 1e-8)
    if not len(ix):
        raise ValueError("Pulse clock requires at least one positive oxygen update.")

    history = [2.34]
    soft = False
    rate = np.empty(len(ix), dtype=np.float64)
    counts = np.empty(len(ix), dtype=int)

    for k, row in enumerate(ix):
        d = float(step[row])
        ref = float(np.median(history[-window:]))
        if oxygen[row] > 2000.0 and ref > 3.7 and 2.45 <= d <= 3.12 and d < 0.76 * ref:
            history = [d]
            ref = d
            soft = True
        midpoint = float(oxygen[row]) - 0.5 * d
        reference = 2.75 if soft else float(np.interp(midpoint, [0.0, 132.0, 240.0, 500.0], [2.34, 2.38, 4.55, 4.70]))
        radius = 0.55 if not soft else 0.60
        ref = float(np.clip(ref, reference - radius, reference + radius))
        n = max(1, int(np.floor(d / ref + 0.5)))
        q = d / n
        recent = float(np.clip(np.median(history[-min(5, window):]), reference - radius, reference + radius))
        if 0.12 < abs(ref - recent) and abs(recent - q) <= abs(ref - q):
            ref = recent
            n = max(1, int(np.floor(d / ref + 0.5)))
            q = d / n
        if 1.75 <= q <= 5.30:
            history.append(q)
        rate[k] = ref
        counts[k] = n

    tick = np.zeros(len(step), dtype=int)
    tick[ix] = counts
    counter = np.cumsum(tick)
    row = np.arange(len(step))
    last = np.maximum.accumulate(np.where(tick > 0, row, 0))
    since = row - last
    t = period * (counter + 1.0 - np.exp2(-since.astype(np.float64)))
    assert t[0] == 0.0 and np.all(np.diff(t) > 0.0), "Clock must be strictly increasing from 0."
    return {"t": t, "ticks": tick}


def causal_lance_flow(t: np.ndarray, oxygen: np.ndarray, lookback_s: float = 10.0) -> np.ndarray:
    """Strictly causal trailing oxygen lance flow rate q_online (m^3/s)."""
    prev = np.maximum(0, np.searchsorted(t, t - lookback_s, side="right") - 1)
    denom = t - t[prev]
    return np.divide(oxygen - oxygen[prev], denom, out=np.zeros(len(t)), where=denom > 0)


def compute_delay(t: np.ndarray, q_online: np.ndarray, lag_mode: str = "30") -> np.ndarray:
    """Strictly causal delay law tau(t): '30', '50', or slope-limited 'two_regime' (51 -> 35 s)."""
    if lag_mode == "two_regime":
        tau = np.interp(q_online, [2.40, 4.35], [51.0, 35.0])
        for i in range(1, len(tau)):
            lim = 0.5 * (t[i] - t[i - 1])
            tau[i] = tau[i - 1] + np.clip(tau[i] - tau[i - 1], -lim, lim)
        return tau
    return np.full(len(t), float(lag_mode), dtype=np.float64)


def scheduled_probe_rows(t: np.ndarray, period_s: float = 30.0, offset_s: float = 0.0) -> np.ndarray:
    """First real observation row at or after each scheduled physical probe tick."""
    ticks = np.arange(offset_s, t[-1] + 1e-9, period_s)
    seen = np.unique(np.searchsorted(t, ticks, side="left"))
    return seen[seen < len(t)]


def detect_gas_flags(oxygen: np.ndarray, gas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Identify gas_fresh (non-repeated updates) and is_long_hold (>=7 identical main-blow rows)."""
    n = len(gas)
    changed = (np.abs(np.diff(gas[:, 0])) > 1e-12) | (np.abs(np.diff(gas[:, 1])) > 1e-12)
    gas_fresh = np.concatenate([[True], changed])

    is_long_hold = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(gas[j, 0] - gas[i, 0]) <= 1e-12 and abs(gas[j, 1] - gas[i, 1]) <= 1e-12:
            j += 1
        if (j - i) >= 7:
            in_main = (oxygen[i:j] >= 220.0) & (oxygen[i:j] <= 3200.0)
            if int(np.sum(in_main)) >= 7:
                is_long_hold[i:j] = True
        i = j
    return gas_fresh, is_long_hold


def align_targets(
    t: np.ndarray,
    oxygen: np.ndarray,
    gas: np.ndarray,
    lag_mode: str = "30",
    max_target_gap: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Align source rows to lag-shifted target arrival times with full subset flags."""
    q_on = causal_lance_flow(t, oxygen)
    tau = compute_delay(t, q_on, lag_mode)
    arrival = t + tau
    valid = (t > 0.0) & (arrival >= t[0]) & (arrival <= t[-1] + 1e-8)

    hi = np.searchsorted(t, arrival, side="left").clip(0, len(t) - 1)
    lo = np.maximum(hi - 1, 0)
    span = t[hi] - t[lo]
    exact = np.isclose(t[hi], arrival, atol=1e-8, rtol=0.0)
    w_hi = np.where(exact | (span <= 1e-9), 1.0, np.clip((arrival - t[lo]) / np.maximum(span, 1e-9), 0.0, 1.0))
    lo = np.where(exact, hi, lo)
    valid &= exact | (span <= max_target_gap + 1e-8)

    nearest = np.where(np.abs(arrival - t[lo]) <= np.abs(t[hi] - arrival), lo, hi)
    y_interp = (1.0 - w_hi)[:, None] * gas[lo] + w_hi[:, None] * gas[hi]
    y_interp[~valid] = np.nan

    gas_fresh, is_long_hold = detect_gas_flags(oxygen, gas)
    dy0 = np.abs(np.gradient(gas[:, 0], t))
    dy1 = np.abs(np.gradient(gas[:, 1], t))
    rate_score = dy0 / max(float(np.percentile(dy0, 90)), 1e-6) + dy1 / max(float(np.percentile(dy1, 90)), 1e-6)
    fast_thr = float(np.percentile(rate_score, 75))
    is_fast_ramp = rate_score[nearest] >= fast_thr

    return {
        "arrival": arrival,
        "tau": tau,
        "valid": valid,
        "y": y_interp,
        "target_seq": nearest + 1,
        "target_seq_lo": lo + 1,
        "target_seq_hi": hi + 1,
        "target_w_hi": w_hi,
        "gas_fresh": gas_fresh[nearest],
        "is_long_hold": is_long_hold[nearest],
        "is_fast_ramp": is_fast_ramp,
    }
