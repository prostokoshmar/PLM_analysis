#!/usr/bin/env python3
"""
Salje-like PLM figure from avalanche detector outputs.

Reuses the avalanche detector physics (energy/CV computation, high-pass,
MAD-based event detection) and changes only the visualization.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.optimize import curve_fit
except ImportError:
    curve_fit = None

from avalanche_detector import (
    compute_frame_difference_energy_and_cv,
    apply_highpass_filter,
    detect_avalanche_events,
)

# =============================================================================
# PARAMETERS - EDIT THESE VALUES
# =============================================================================

OUTPUT_FIG = "output/plm_salje_like.png"

# Copied from avalanche_detector.py (paths and parameters)
VIDEO_PATH = "output/LAO_enhanced_domains.mov"
ROIS = None
V_MAX = 70.0
K_THRESHOLD = 4.0
MIN_EVENT_DURATION = 2
HP_WINDOW_S = 0.5
HP_CLIP_NEG = True
USE_LOCAL_MAD = True
MAD_WINDOW_S = 1.0

# Voltage map: 0 -> V_MAX -> 0 across the full video duration

SIGNAL_SOURCE = "cv"     # "cv" or "energy" for the plotted PLM signal
DETECTION_SOURCE = "energy"  # "energy" or "cv" for avalanche detection

BRANCH = "up"             # "up" or "down" monotonic branch of the sweep
X_AXIS = "voltage"        # "time" or "voltage"

TARGET_HZ = 0.8           # Coarse-grain to 0.5-1 Hz for the green curve
MEDIAN_WINDOW_S = 60.0    # Large window for the envelope in seconds

FIT_STRETCHED_EXP = True  # Optional dashed red fit to the envelope

SHOW_STATE_DEBUG = False  # Plot cumulative state before coarse-grain
SHOW_EVENT_MARKERS = True  # Overlay event positions (subsampled)
EVENT_MARKERS_MAX = 30     # Max markers to avoid a forest

# =============================================================================
# HELPERS
# =============================================================================

def build_voltage(times):
    """Create a 0 -> V_MAX -> 0 triangular ramp over full video duration."""
    t0, t1 = times[0], times[-1]
    mid = t0 + 0.5 * (t1 - t0)
    v = np.zeros_like(times, dtype=float)
    up_mask = times <= mid
    down_mask = times > mid
    v[up_mask] = V_MAX * (times[up_mask] - t0) / max(1e-12, (mid - t0))
    v[down_mask] = V_MAX * (t1 - times[down_mask]) / max(1e-12, (t1 - mid))
    return v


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


def build_state_from_events(times, events):
    """Cumulative state S(t) from integrated event sizes."""
    state = np.zeros_like(times, dtype=float)
    for e in events:
        idx = int(e["start_idx"])
        if 0 <= idx < len(state):
            state[idx:] += float(e["integrated_energy"])
    return state

# =============================================================================
# MAIN
# =============================================================================

def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    energy_raw, cv_trace, fps, times = compute_frame_difference_energy_and_cv(
        VIDEO_PATH, ROIS
    )

    signal_raw = energy_raw if SIGNAL_SOURCE == "energy" else cv_trace
    detect_raw = energy_raw if DETECTION_SOURCE == "energy" else cv_trace

    signal_hp, _ = apply_highpass_filter(
        detect_raw, fps, window_s=HP_WINDOW_S, clip_negative=HP_CLIP_NEG
    )

    voltages = build_voltage(times)

    events, _ = detect_avalanche_events(
        signal_hp,
        times,
        fps,
        voltages,
        K=K_THRESHOLD,
        min_duration=MIN_EVENT_DURATION,
        use_local_mad=USE_LOCAL_MAD,
        mad_window_s=MAD_WINDOW_S,
    )

    start, end = longest_monotonic_segment(voltages, direction=BRANCH)
    times = times[start:end + 1]
    voltages = voltages[start:end + 1]
    signal_raw = signal_raw[start:end + 1]

    events = [
        {
            **e,
            "start_idx": e["start_idx"] - start,
            "end_idx": e["end_idx"] - start,
        }
        for e in events
        if e["start_idx"] >= start and e["end_idx"] <= end
    ]

    state = build_state_from_events(times, events)

    if SHOW_STATE_DEBUG:
        plt.figure(figsize=(8, 3))
        plt.plot(times, state, color="black", linewidth=1.0)
        plt.title("PLM cumulative state (debug)")
        plt.xlabel("Time (s)")
        plt.ylabel("Cumulative state")
        plt.tight_layout()
        plt.show()

    times_cg, state_cg, volt_cg = coarse_grain(
        times, state, voltages, target_hz=TARGET_HZ
    )

    window_points = int(round(MEDIAN_WINDOW_S * TARGET_HZ))
    envelope = running_median(state_cg, window_points)

    fit_curve = fit_stretched_exponential(times_cg, envelope) if FIT_STRETCHED_EXP else None

    step_curve = envelope.copy()

    x = times_cg if X_AXIS == "time" else volt_cg
    x_label = "Time (s)" if X_AXIS == "time" else "Voltage (V)"

    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    ax.plot(x, step_curve, color="black", linewidth=1.4, alpha=0.9, label="Jerky steps")
    ax.plot(x, envelope, color="green", linewidth=2.2, alpha=0.9, label="Smooth envelope")

    if SHOW_EVENT_MARKERS and len(events) > 0:
        events_sorted = sorted(events, key=lambda e: e["integrated_energy"], reverse=True)
        events_sorted = events_sorted[:EVENT_MARKERS_MAX]
        if X_AXIS == "time":
            marker_x = [times[int(e["start_idx"]) ] for e in events_sorted]
        else:
            marker_x = [voltages[int(e["start_idx"]) ] for e in events_sorted]
        for mx in marker_x:
            ax.axvline(mx, color="gray", linewidth=0.6, alpha=0.3)

    if fit_curve is not None:
        ax.plot(x, fit_curve, color="red", linestyle="--", linewidth=1.2, label="Stretched-exp fit")

    ax.set_xlabel(x_label)
    ax.set_ylabel("PLM cumulative state")
    ax.grid(True, alpha=0.25)
    ax.set_title("Salje-like PLM Jerky Response")
    ax.legend(loc="best")

    os.makedirs(os.path.dirname(OUTPUT_FIG), exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300)
    plt.show()

    print(f"Saved figure to: {OUTPUT_FIG}")
    print(f"Events used: {len(events)}")


if __name__ == "__main__":
    main()
