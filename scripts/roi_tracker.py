#!/usr/bin/env python3
"""
ROI Intensity Tracker for PLM Videos

Tracks mean intensity and standard deviation inside rectangular ROIs
across all frames of a PLM video. Maps frame index to a triangular
voltage ramp and plots the result.

Usage:
    1. Edit PARAMETERS section below
    2. Run: python roi_tracker.py

Plot modes (selected interactively at runtime):
    1) Average all ROIs — single intensity plot
    2) Sum all ROIs     — single intensity plot
    3) Separate plot per ROI with location preview
    4) CV (STD/Mean) — averaged across all ROIs
    5) CV (STD/Mean) — separate per ROI
    6) Create output video with ROIs drawn on every frame
    7) STD of all ROIs overlaid
    8) Sum of STD across all ROIs
"""

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import json
from pathlib import Path
from datetime import datetime

# =============================================================================
# PARAMETERS — EDIT THESE VALUES
# =============================================================================

# Input video — use a path relative to this script or an absolute path
VIDEO_PATH = "/Volumes/T7/LAO/20_Apr_trans/PLM/stab/cap22_stab.mov"

# ROI library JSON (auto-created if missing)
ROI_LIBRARY_PATH = "saved_rois.json"

# Voltage ramp: triangular 0 → V_MAX → 0 over full video duration
V_MAX = 70.0

# Smoothing applied to all plots
ENABLE_SMOOTHING   = True
SMOOTHING_STRENGTH = 5   # moving-average window size (frames)

# Output directory for saved plots / video
OUTPUT_DIR = "output"

# =============================================================================
# SHARED UTILITIES
# =============================================================================

def smooth_1d(signal: np.ndarray, window: int) -> np.ndarray:
    """Moving-average smoothing with reflect-padding at edges."""
    window = int(window)
    if window <= 1:
        return signal
    pad = window // 2
    padded = np.pad(signal, pad, mode="reflect")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    result = np.convolve(padded, kernel, mode="same")
    return result[pad:-pad]


def build_voltage(n_frames: int, v_max: float = V_MAX) -> np.ndarray:
    """Triangular ramp 0 → v_max → 0 over n_frames samples."""
    half = n_frames // 2
    up   = np.linspace(0.0, v_max, half, endpoint=False)
    down = np.linspace(v_max, 0.0, n_frames - half)
    return np.concatenate([up, down])


def _forward_mask(x_values: np.ndarray) -> np.ndarray:
    return np.gradient(x_values) >= 0


def colored_segments(ax, x, y, label, color, linewidth=2.5):
    """
    Plot a signal with solid lines on the forward voltage sweep
    and dashed lines on the backward sweep.
    """
    fwd = _forward_mask(x)
    start   = 0
    used    = False

    for i in range(1, len(x)):
        if fwd[i] != fwd[start]:
            ls = "-" if fwd[start] else "--"
            ax.plot(x[start:i], y[start:i], color=color, linestyle=ls,
                    linewidth=linewidth, label=(label if not used else None))
            used = True
            start = i

    ls = "-" if fwd[start] else "--"
    ax.plot(x[start:], y[start:], color=color, linestyle=ls,
            linewidth=linewidth, label=(label if not used else None))


def _sweep_legend_handles():
    return [
        Line2D([0], [0], color="gray", linestyle="-",  linewidth=2, label="Forward"),
        Line2D([0], [0], color="gray", linestyle="--", linewidth=2, label="Backward"),
    ]


def _save(fig, prefix: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUTPUT_DIR, f"{prefix}_{ts}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {path}")
    return path


# =============================================================================
# ROI LIBRARY (LOAD / SAVE / MANAGE)
# =============================================================================

def load_rois(json_path: str) -> list[dict]:
    if not os.path.exists(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Warning: cannot load ROI file ({exc}). Starting empty.")
        return []
    rois = data if isinstance(data, list) else data.get("rois", [])
    out = []
    for entry in rois:
        coords = entry.get("coords") if isinstance(entry, dict) else None
        if coords and len(coords) == 4:
            out.append({
                "name":   entry.get("name", f"ROI {len(out)+1}"),
                "coords": list(map(int, coords)),
            })
    return out


def save_rois(json_path: str, rois: list[dict]):
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"rois": rois}, f, indent=2)
    except OSError as exc:
        print(f"Warning: could not save ROIs: {exc}")


# =============================================================================
# INTERACTIVE ROI DRAWING
# =============================================================================

class _RoiState:
    """Encapsulates mutable state for the mouse-draw callback."""
    def __init__(self):
        self.pt1      = None
        self.pt2      = None
        self._drawing = False
        self.preview  = None


def _make_mouse_callback(state: _RoiState, base_frame: np.ndarray):
    def callback(event, x, y, flags, _param):
        frame_copy = base_frame.copy()
        if event == cv2.EVENT_LBUTTONDOWN:
            state._drawing = True
            state.pt1 = (x, y)
            state.pt2 = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state._drawing:
            state.pt2 = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state._drawing = False
            state.pt2 = (x, y)
        if state.pt1 and state.pt2:
            cv2.rectangle(frame_copy, state.pt1, state.pt2, (0, 255, 0), 2)
        state.preview = frame_copy
    return callback


def draw_single_roi(video_path: str) -> tuple[int, int, int, int] | None:
    """Open first frame, let user drag a rectangle ROI. Returns (x1,y1,x2,y2) or None."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Cannot read first frame.")

    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    state         = _RoiState()
    state.preview = frame.copy()
    win = "Draw ROI  [SPACE/ENTER=confirm  C=clear  ESC=cancel]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _make_mouse_callback(state, frame))

    while True:
        cv2.imshow(win, state.preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and state.pt1 and state.pt2:
            break
        elif key in (ord("c"), ord("C")):
            state.pt1 = state.pt2 = None
            state.preview = frame.copy()
        elif key == 27:
            state.pt1 = state.pt2 = None
            break

    try:
        cv2.destroyWindow(win)
        cv2.waitKey(1)
    except Exception:
        pass

    if state.pt1 is None or state.pt2 is None:
        return None
    x1 = min(state.pt1[0], state.pt2[0])
    y1 = min(state.pt1[1], state.pt2[1])
    x2 = max(state.pt1[0], state.pt2[0])
    y2 = max(state.pt1[1], state.pt2[1])
    return (x1, y1, x2, y2) if (x2 - x1 > 4 and y2 - y1 > 4) else None


# =============================================================================
# ROI MANAGER CLI
# =============================================================================

def manage_roi_library(video_path: str,
                        json_path: str = ROI_LIBRARY_PATH
                        ) -> list[tuple[int, int, int, int]]:
    """Interactive CLI to add / edit / delete ROIs and return selected ones."""
    rois = load_rois(json_path)

    def _list():
        if not rois:
            print("  (no saved ROIs)")
        else:
            for i, r in enumerate(rois, 1):
                x1, y1, x2, y2 = r["coords"]
                print(f"  [{i}] {r['name']}: ({x1},{y1}) → ({x2},{y2})")

    while True:
        print("\n── ROI Manager ─────────────────────────")
        _list()
        print("  1) Use ROIs for analysis")
        print("  2) Add new ROI")
        print("  3) Re-draw existing ROI")
        print("  4) Delete ROI")
        print("  5) Rename ROI")
        print("  0) Cancel")
        choice = input("Select: ").strip()

        if choice == "1":
            if not rois:
                print("  No ROIs yet.")
                continue
            sel = input("Indices to include (blank = all): ").strip()
            if not sel:
                chosen = rois
            else:
                idxs = []
                for tok in sel.split(","):
                    tok = tok.strip()
                    if tok.isdigit():
                        i = int(tok) - 1
                        if 0 <= i < len(rois):
                            idxs.append(i)
                        else:
                            print(f"  Index {tok} out of range.")
                    else:
                        print(f"  Invalid: '{tok}'")
                if not idxs:
                    continue
                chosen = [rois[i] for i in idxs]
            return [tuple(r["coords"]) for r in chosen]

        elif choice == "2":
            roi = draw_single_roi(video_path)
            if roi is None:
                print("  Cancelled.")
                continue
            name = input(f"Name [{f'ROI {len(rois)+1}'}]: ").strip() or f"ROI {len(rois)+1}"
            rois.append({"name": name, "coords": list(roi)})
            save_rois(json_path, rois)
            print(f"  Saved '{name}'.")

        elif choice == "3":
            if not rois:
                print("  No ROIs."); continue
            idx = input("Index to re-draw: ").strip()
            if not idx.isdigit() or not (1 <= int(idx) <= len(rois)):
                print("  Invalid."); continue
            roi = draw_single_roi(video_path)
            if roi is None:
                print("  Cancelled."); continue
            rois[int(idx)-1]["coords"] = list(roi)
            save_rois(json_path, rois)
            print("  Updated.")

        elif choice == "4":
            if not rois:
                print("  No ROIs."); continue
            idx = input("Index to delete: ").strip()
            if not idx.isdigit() or not (1 <= int(idx) <= len(rois)):
                print("  Invalid."); continue
            removed = rois.pop(int(idx)-1)
            save_rois(json_path, rois)
            print(f"  Deleted '{removed['name']}'.")

        elif choice == "5":
            if not rois:
                print("  No ROIs."); continue
            idx = input("Index to rename: ").strip()
            if not idx.isdigit() or not (1 <= int(idx) <= len(rois)):
                print("  Invalid."); continue
            name = input(f"New name: ").strip()
            if not name:
                print("  Name cannot be empty."); continue
            rois[int(idx)-1]["name"] = name
            save_rois(json_path, rois)
            print("  Renamed.")

        elif choice == "0":
            return []

        else:
            print("  Unknown option.")


# =============================================================================
# INTENSITY TRACKING
# =============================================================================

def track_multiple_rois(
    video_path: str,
    rois: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass intensity tracking for multiple ROIs.

    Returns:
        times          – frame indices (1-D, length T)
        mean_matrix    – shape (n_rois, T) mean intensity per ROI
        std_matrix     – shape (n_rois, T) std intensity per ROI
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    n = len(rois)
    means = [[] for _ in range(n)]
    stds  = [[] for _ in range(n)]
    t     = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]

        for i, (x1, y1, x2, y2) in enumerate(rois):
            xa, xb = max(0, min(w, x1)), max(0, min(w, x2))
            ya, yb = max(0, min(h, y1)), max(0, min(h, y2))
            if xb > xa and yb > ya:
                patch = gray[ya:yb, xa:xb].astype(np.float32)
                means[i].append(float(patch.mean()))
                stds[i].append(float(patch.std()))
            else:
                means[i].append(np.nan)
                stds[i].append(np.nan)
        t += 1

    cap.release()

    times       = np.arange(t, dtype=np.float32)
    mean_matrix = np.array(means, dtype=np.float32)
    std_matrix  = np.array(stds,  dtype=np.float32)
    return times, mean_matrix, std_matrix


# =============================================================================
# PLOT MODES
# =============================================================================

def _get_first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Cannot read first frame.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def plot_intensity_averaged(x, mean_matrix, std_matrix):
    mean = np.nanmean(mean_matrix, axis=0)
    std  = np.nanmean(std_matrix,  axis=0)
    if ENABLE_SMOOTHING:
        mean = smooth_1d(mean, SMOOTHING_STRENGTH)
        std  = smooth_1d(std,  SMOOTHING_STRENGTH)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    colored_segments(ax1, x, mean, "Mean (avg ROIs)", colors[0])
    ax1.set_ylabel("Mean Intensity")
    ax1.set_title("Mean Intensity — All ROIs Averaged")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    colored_segments(ax2, x, std, "Std (avg ROIs)", colors[1])
    ax2.set_xlabel("Voltage (V)")
    ax2.set_ylabel("Std Intensity")
    ax2.set_title("Std Deviation — All ROIs Averaged")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    _save(fig, "intensity_averaged")
    plt.show()


def plot_intensity_summed(x, mean_matrix, std_matrix):
    mean = np.nansum(mean_matrix, axis=0)
    std  = np.nansum(std_matrix,  axis=0)
    if ENABLE_SMOOTHING:
        mean = smooth_1d(mean, SMOOTHING_STRENGTH)
        std  = smooth_1d(std,  SMOOTHING_STRENGTH)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    colored_segments(ax1, x, mean, "Mean (sum ROIs)", colors[0])
    ax1.set_ylabel("Sum of Mean Intensity")
    ax1.set_title("Mean Intensity — All ROIs Summed")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    colored_segments(ax2, x, std, "Std (sum ROIs)", colors[1])
    ax2.set_xlabel("Voltage (V)")
    ax2.set_ylabel("Sum of Std Intensity")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    _save(fig, "intensity_summed")
    plt.show()


def plot_intensity_separate(x, mean_matrix, std_matrix, rois, video_path):
    n = len(rois)
    first = _get_first_frame(video_path)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig = plt.figure(figsize=(16, 4 * n))
    for i, (x1, y1, x2, y2) in enumerate(rois):
        m = mean_matrix[i]
        s = std_matrix[i]
        if ENABLE_SMOOTHING:
            m = smooth_1d(m, SMOOTHING_STRENGTH)
            s = smooth_1d(s, SMOOTHING_STRENGTH)

        # ROI preview
        preview = cv2.cvtColor(first.copy(), cv2.COLOR_GRAY2RGB)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 10)
        cv2.putText(preview, f"ROI {i+1}", (x1, max(y1-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 6)

        ax_loc  = plt.subplot(n, 3, i * 3 + 1)
        ax_mean = plt.subplot(n, 3, i * 3 + 2)
        ax_std  = plt.subplot(n, 3, i * 3 + 3)

        ax_loc.imshow(preview)
        ax_loc.set_title(f"ROI {i+1} Location")
        ax_loc.axis("off")

        c = colors[i % len(colors)]
        colored_segments(ax_mean, x, m, "Mean", c)
        ax_mean.set_ylabel("Mean Intensity")
        ax_mean.set_title(f"ROI {i+1} — Mean Intensity")
        ax_mean.grid(True, alpha=0.3)
        ax_mean.legend(fontsize=8)
        if i == n - 1:
            ax_mean.set_xlabel("Voltage (V)")

        colored_segments(ax_std, x, s, "Std", c)
        ax_std.set_ylabel("Std Intensity")
        ax_std.set_title(f"ROI {i+1} — Std Deviation")
        ax_std.grid(True, alpha=0.3)
        ax_std.legend(fontsize=8)
        if i == n - 1:
            ax_std.set_xlabel("Voltage (V)")

    fig.tight_layout()
    _save(fig, "intensity_separate_rois")
    plt.show()


def plot_cv_averaged(x, mean_matrix, std_matrix):
    mean = np.nanmean(mean_matrix, axis=0)
    std  = np.nanmean(std_matrix,  axis=0)
    cv   = np.where(mean > 1e-6, std / mean, 0.0)
    if ENABLE_SMOOTHING:
        cv = smooth_1d(cv, SMOOTHING_STRENGTH)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(10, 6))
    colored_segments(ax, x, cv, "CV (avg ROIs)", colors[0])
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("CV = STD / Mean")
    ax.set_title("Coefficient of Variation — All ROIs Averaged")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, "cv_averaged")
    plt.show()


def plot_cv_separate(x, mean_matrix, std_matrix, rois, video_path):
    n = len(rois)
    first  = _get_first_frame(video_path)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig = plt.figure(figsize=(11, 4 * n))
    for i, (x1, y1, x2, y2) in enumerate(rois):
        m = mean_matrix[i]
        s = std_matrix[i]
        cv = np.where(m > 1e-6, s / m, 0.0)
        if ENABLE_SMOOTHING:
            cv = smooth_1d(cv, SMOOTHING_STRENGTH)

        preview = cv2.cvtColor(first.copy(), cv2.COLOR_GRAY2RGB)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 5)
        cv2.putText(preview, f"ROI {i+1}", (x1, max(y1-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 3)

        ax_loc = plt.subplot(n, 2, i * 2 + 1)
        ax_cv  = plt.subplot(n, 2, i * 2 + 2)

        ax_loc.imshow(preview)
        ax_loc.set_title(f"ROI {i+1} Location")
        ax_loc.axis("off")

        c = colors[i % len(colors)]
        colored_segments(ax_cv, x, cv, "CV", c)
        ax_cv.set_ylabel("CV = STD/Mean")
        ax_cv.set_title(f"ROI {i+1} — Coefficient of Variation")
        ax_cv.grid(True, alpha=0.3)
        ax_cv.legend(fontsize=8)
        if i == n - 1:
            ax_cv.set_xlabel("Voltage (V)")

    fig.tight_layout()
    _save(fig, "cv_separate_rois")
    plt.show()


def plot_std_overlay(x, std_matrix, rois, video_path):
    n      = len(rois)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(12, 6))

    for i in range(n):
        s = std_matrix[i]
        if ENABLE_SMOOTHING:
            s = smooth_1d(s, SMOOTHING_STRENGTH)
        colored_segments(ax, x, s, f"ROI {i+1}", colors[i % len(colors)],
                         linewidth=2.0)

    first_legend = ax.legend(loc="upper left", fontsize=9)
    ax.add_artist(first_legend)
    ax.legend(handles=_sweep_legend_handles(), loc="upper right", fontsize=9)
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Std Intensity")
    ax.set_title("Std Deviation — All ROIs Overlaid")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "std_all_rois")
    plt.show()


def plot_std_sum(x, std_matrix, video_path):
    s = np.nansum(std_matrix, axis=0)
    if ENABLE_SMOOTHING:
        s = smooth_1d(s, SMOOTHING_STRENGTH)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(10, 6))
    colored_segments(ax, x, s, f"Sum Std ({std_matrix.shape[0]} ROIs)", colors[0])
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Sum of Std Intensity")
    ax.set_title(f"Sum of Std — All ROIs  (n={std_matrix.shape[0]})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, "std_sum_all_rois")
    plt.show()


def create_roi_video(video_path: str,
                     rois: list[tuple[int, int, int, int]]) -> str:
    """Write a copy of the video with all ROIs drawn on every frame."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_p  = os.path.join(OUTPUT_DIR, f"video_with_rois_{ts}.mov")
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out    = cv2.VideoWriter(out_p, fourcc, fps, (w, h))

    print(f"  Writing {total} frames to {out_p} …")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for j, (x1, y1, x2, y2) in enumerate(rois, 1):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ROI {j}", (x1, max(y1-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        out.write(frame)
        idx += 1
        if idx % 200 == 0:
            print(f"    {idx}/{total}", end="\r")

    cap.release()
    out.release()
    print(f"\n  Saved: {out_p}")
    return out_p


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "#" * 60)
    print("# ROI INTENSITY TRACKER")
    print("#" * 60)

    video = VIDEO_PATH
    if not os.path.exists(video):
        raise FileNotFoundError(f"Video not found: {video}")

    # Select ROIs
    rois = manage_roi_library(video, ROI_LIBRARY_PATH)
    if not rois:
        print("No ROIs selected. Exiting.")
        return

    print(f"\nTracking {len(rois)} ROI(s)…")
    times, mean_matrix, std_matrix = track_multiple_rois(video, rois)

    n_frames = times.shape[0]
    voltages = build_voltage(n_frames)

    print(f"  Tracked {n_frames} frames.")

    print("\nPlotting options:")
    print("  1) Average all ROIs (single plot)")
    print("  2) Sum all ROIs (single plot)")
    print("  3) Separate plot per ROI with location preview")
    print("  4) CV (STD/Mean) — averaged across ROIs")
    print("  5) CV (STD/Mean) — separate per ROI")
    print("  6) Create output video with ROIs drawn")
    print("  7) STD of all ROIs overlaid")
    print("  8) Sum of STD across all ROIs")
    choice = input("Select mode [1–8]: ").strip()

    if choice == "2":
        plot_intensity_summed(voltages, mean_matrix, std_matrix)
    elif choice == "3":
        plot_intensity_separate(voltages, mean_matrix, std_matrix, rois, video)
    elif choice == "4":
        plot_cv_averaged(voltages, mean_matrix, std_matrix)
    elif choice == "5":
        plot_cv_separate(voltages, mean_matrix, std_matrix, rois, video)
    elif choice == "6":
        create_roi_video(video, rois)
    elif choice == "7":
        plot_std_overlay(voltages, std_matrix, rois, video)
    elif choice == "8":
        plot_std_sum(voltages, std_matrix, video)
    else:
        plot_intensity_averaged(voltages, mean_matrix, std_matrix)


if __name__ == "__main__":
    main()
