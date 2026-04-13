#!/usr/bin/env python3
"""
Salje-like jerky response plotter for PLM avalanche events.

Assumes you already have:
  - times: full-resolution time array (seconds)
  - voltages: full-resolution voltage array (optional)
  - events: list of dicts with keys:
      start_time, start_idx, integrated_energy, V_peak, V_start, V_end

No detection logic is included here.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.optimize import curve_fit
except ImportError:
    curve_fit = None

# =============================================================================
# USER DATA (FILL THESE IN)
# =============================================================================

# Full-resolution arrays
TIMES = None        # np.ndarray shape (N,)
VOLTAGES = None     # np.ndarray shape (N,) or None
EVENTS = None       # list of dicts

# Output
OUTPUT_FIG = "output/plm_salje_like_plot_only.png"

# Plot options
X_AXIS = "time"     # "time" or "voltage"
BRANCH = "up"       # "up" or "down"
S0 = 0.0            # baseline offset for the state

# Coarse-grain and envelope
TARGET_HZ = 0.8     # 0.5-1 Hz equivalent
MEDIAN_WINDOW_S = 60.0
FIT_STRETCHED_EXP = True

# =============================================================================
# HELPERS
# =============================================================================

def longest_monotonic_segment(values, direction="up"):
    """Return start/end indices of the longest monotonic segment."""
    dv = np.diff(values)
    mask = dv >= 0 if direction == "up" else dv <= 0

    best_start = 0
    best_end = len(values) - 1
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < n and mask[i]:
            i += 1
        end = i
        if (end - start) > (best_end - best_start):
            best_start = start
            best_end = end
    return best_start, best_end


def coarse_grain(t, y, v=None, target_hz=1.0):
    """Block-average to the target sampling rate."""
    bin_s = 1.0 / max(1e-12, target_hz)
    edges = np.arange(t[0], t[-1] + bin_s, bin_s)
    if len(edges) < 2:
        return t.copy(), y.copy(), None if v is None else v.copy()

    idx = np.digitize(t, edges) - 1
    n_bins = len(edges) - 1

    t_b = []
    y_b = []
    v_b = []
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        t_b.append(np.mean(t[mask]))
        y_b.append(np.mean(y[mask]))
        if v is not None:
            v_b.append(np.mean(v[mask]))

    t_b = np.array(t_b)
    y_b = np.array(y_b)
    v_b = None if v is None else np.array(v_b)
    return t_b, y_b, v_b


def running_median(y, window_points):
    """Running median with edge handling."""
    if window_points < 3:
        return y.copy()
    if window_points % 2 == 0:
        window_points += 1

    half = window_points // 2
    out = np.zeros_like(y, dtype=float)
    for i in range(len(y)):
        a = max(0, i - half)
        b = min(len(y), i + half + 1)
        out[i] = np.median(y[a:b])
    return out


def stretched_exp(t, s0, a, tau, beta):
    return s0 - a * (1.0 - np.exp(-((t / tau) ** beta)))


def fit_stretched_exponential(t, y):
    """Fit stretched exponential; return fitted curve or None."""
    if curve_fit is None:
        return None

    t0 = t - t[0]
    s0 = y[0]
    a0 = y[0] - y[-1]
    tau0 = 0.3 * (t0[-1] - t0[0] + 1e-12)
    beta0 = 0.7

    p0 = [s0, a0, tau0, beta0]
    bounds = ([-np.inf, -np.inf, 1e-6, 0.1], [np.inf, np.inf, np.inf, 2.5])

    try:
        popt, _ = curve_fit(stretched_exp, t0, y, p0=p0, bounds=bounds, maxfev=5000)
        return stretched_exp(t0, *popt)
    except Exception:
        return None


def build_state_from_events(times, events, s0=0.0):
    """S(t) = S0 - sum_{t_i < t} A_i using integrated_energy as A_i."""
    state = np.full_like(times, s0, dtype=float)
    for e in events:
        idx = int(e["start_idx"])
        if 0 <= idx < len(state):
            state[idx:] -= float(e["integrated_energy"])
    return state

# =============================================================================
# MAIN
# =============================================================================

def main():
    if TIMES is None or EVENTS is None:
        raise ValueError("TIMES and EVENTS must be provided")

    times = np.asarray(TIMES, dtype=float)
    voltages = None if VOLTAGES is None else np.asarray(VOLTAGES, dtype=float)

    if voltages is not None:
        start, end = longest_monotonic_segment(voltages, direction=BRANCH)
        times = times[start:end + 1]
        voltages = voltages[start:end + 1]
        events = [
            e for e in EVENTS
            if e["start_idx"] >= start and e["start_idx"] <= end
        ]
    else:
        events = EVENTS

    state = build_state_from_events(times, events, s0=S0)

    times_cg, state_cg, volt_cg = coarse_grain(
        times, state, voltages, target_hz=TARGET_HZ
    )

    window_points = int(round(MEDIAN_WINDOW_S * TARGET_HZ))
    envelope = running_median(state_cg, window_points)

    fit_curve = fit_stretched_exponential(times_cg, envelope) if FIT_STRETCHED_EXP else None

    x = times_cg if X_AXIS == "time" else volt_cg
    x_label = "Time (s)" if X_AXIS == "time" else "Voltage (V)"

    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    ax.plot(x, state_cg, color="black", linewidth=1.4, alpha=0.9, label="Jerky state")
    ax.plot(x, envelope, color="green", linewidth=2.2, alpha=0.9, label="Smooth envelope")

    if fit_curve is not None:
        ax.plot(x, fit_curve, color="red", linestyle="--", linewidth=1.2, label="Stretched-exp fit")

    ax.set_xlabel(x_label)
    ax.set_ylabel("PLM cumulative state")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    os.makedirs(os.path.dirname(OUTPUT_FIG), exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300)
    plt.show()

    print(f"Saved figure to: {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
