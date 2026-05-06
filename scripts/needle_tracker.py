#!/usr/bin/env python3
"""
Needle Domain Tracker for PLM Videos

Detects and tracks individual needle-shaped / stripe ferroelectric domains.
Works on the original colour PLM video using HSV saturation segmentation.
Records tip position (x, y) and needle length as a function of voltage.

Usage:
    1. Edit PARAMETERS section below
    2. Run: python needle_tracker.py

Workflow:
    1. User draws a rectangular ROI on the first frame
    2. Script auto-detects needle-shaped domains inside that ROI
    3. User clicks to confirm which needles to track, then clicks each tip
    4. Script tracks all frames with sparse optical flow (fast for 200k frames)
    5. Every REDETECT_INTERVAL frames the needle is re-fitted to correct drift
    6. Results written to CSV progressively and plotted at the end
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
from pathlib import Path
from datetime import datetime

# =============================================================================
# PARAMETERS — EDIT THESE VALUES
# =============================================================================

VIDEO_PATH = "/Volumes/T7/LAO/20_Apr_trans/PLM/stab/cap22_stab.mov"
OUTPUT_DIR = "output/needles"

# Voltage ramp: triangular 0 → V_MAX → 0 over the full video
V_MAX = 70.0

# --- Needle detection (colour video) ---
# Detection works on the HSV saturation channel.
# Stripe domains appear coloured (high saturation) against a greyer background.

SAT_THRESHOLD    = 0        # 0 = Otsu auto-threshold on saturation channel
                             # set e.g. 40 to override

MIN_NEEDLE_AREA  = 300      # px²  — ignore smaller blobs (noise)
MAX_NEEDLE_AREA  = 80_000   # px²  — ignore giant blobs (whole domain wall)
MIN_ASPECT_RATIO = 3.0      # major/minor axis ratio to qualify as needle/stripe
MAX_ASPECT_RATIO = 200.0    # sanity cap

# Vertical bias: stripe domains run top-to-bottom.
# Accept needles whose major axis is within this many degrees of vertical (90°).
# Set to 90 to accept any orientation.
VERTICAL_TOLERANCE_DEG = 45.0

# Morphological closing to bridge broken stripes (vertical kernel)
MORPH_CLOSE_H = 30   # height of vertical closing kernel (px)
MORPH_CLOSE_W = 3    # width

# --- Tracking ---
REDETECT_INTERVAL = 200    # re-fit needle shape every N frames
SAVE_INTERVAL     = 1000   # flush CSV every N frames
MAX_DRIFT_PX      = 60.0   # optical flow point considered lost beyond this

# Lucas-Kanade settings
LK_WIN_SIZE  = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)

# =============================================================================
# VOLTAGE
# =============================================================================

def build_voltage(n_frames: int, v_max: float = V_MAX) -> np.ndarray:
    half = n_frames // 2
    up   = np.linspace(0.0, v_max, half, endpoint=False)
    down = np.linspace(v_max, 0.0, n_frames - half)
    return np.concatenate([up, down])

# =============================================================================
# FRAME UTILITIES
# =============================================================================

def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame.copy()


def saturation_mask(frame: np.ndarray) -> np.ndarray:
    """
    Binary mask of highly-saturated (coloured) pixels.
    Works on colour or grayscale frames.
    """
    if frame.ndim == 2:
        # Grayscale — fall back to CLAHE + Otsu on intensity
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(frame)
        _, mask = cv2.threshold(enhanced, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    if SAT_THRESHOLD == 0:
        _, mask = cv2.threshold(sat, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(sat, SAT_THRESHOLD, 255, cv2.THRESH_BINARY)

    return mask

# =============================================================================
# NEEDLE DETECTION
# =============================================================================

def detect_needles(frame: np.ndarray,
                   roi: tuple[int, int, int, int]) -> list[dict]:
    """
    Detect needle/stripe shaped domain contours inside a rectangular ROI.

    Returns list of dicts with keys:
        center, tip1, tip2   — (x, y) in full-frame coordinates
        length, width        — major/minor ellipse axes (pixels)
        angle                — ellipse angle (degrees, 0–180)
        contour              — numpy contour in full-frame coords
    """
    x1, y1, x2, y2 = roi
    region = frame[y1:y2, x1:x2]

    # --- Segmentation ---
    mask = saturation_mask(region)

    # Vertical closing to bridge gaps within the same stripe
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (MORPH_CLOSE_W, MORPH_CLOSE_H))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # --- Contours ---
    contours, _ = cv2.findContours(mask,
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    needles = []
    for cnt in contours:
        if len(cnt) < 5:
            continue
        area = cv2.contourArea(cnt)
        if area < MIN_NEEDLE_AREA or area > MAX_NEEDLE_AREA:
            continue

        ellipse = cv2.fitEllipse(cnt)
        (cx, cy), (minor_ax, major_ax), angle = ellipse

        if minor_ax < 1.0:
            continue
        aspect = major_ax / minor_ax
        if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
            continue

        # Vertical bias check:
        # cv2 angle is degrees from horizontal (0–180).
        # Vertical = 90°. Accept if within VERTICAL_TOLERANCE_DEG of 90°.
        angle_from_vertical = abs(angle - 90.0)
        if angle_from_vertical > VERTICAL_TOLERANCE_DEG:
            continue

        # Endpoints of major axis (in ROI-local coords)
        angle_rad = np.deg2rad(angle)
        half = major_ax / 2.0
        t1 = (cx + half * np.sin(angle_rad),
               cy - half * np.cos(angle_rad))
        t2 = (cx - half * np.sin(angle_rad),
               cy + half * np.cos(angle_rad))

        def to_global(pt):
            return (float(pt[0]) + x1, float(pt[1]) + y1)

        needles.append({
            "center":  to_global((cx, cy)),
            "tip1":    to_global(t1),
            "tip2":    to_global(t2),
            "length":  float(major_ax),
            "width":   float(minor_ax),
            "angle":   float(angle),
            "contour": cnt + np.array([[x1, y1]]),
        })

    return needles


def refit_needle(gray_frame: np.ndarray,
                 tip_xy: np.ndarray,
                 search_radius: int = 80) -> dict | None:
    """Re-fit a needle near the current tracked tip. Returns updated dict or None."""
    h, w = gray_frame.shape[:2]
    tx, ty = int(tip_xy[0]), int(tip_xy[1])
    x1 = max(0, tx - search_radius)
    y1 = max(0, ty - search_radius)
    x2 = min(w, tx + search_radius)
    y2 = min(h, ty + search_radius)

    bgr = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
    candidates = detect_needles(bgr, (x1, y1, x2, y2))
    if not candidates:
        return None

    def dist(n):
        cx, cy = n["center"]
        return (cx - tx) ** 2 + (cy - ty) ** 2

    return min(candidates, key=dist)

# =============================================================================
# INTERACTIVE ROI DRAWING
# =============================================================================

class _RoiState:
    def __init__(self):
        self.pt1 = self.pt2 = None
        self._drawing = False
        self.preview  = None


def _make_roi_callback(state: _RoiState, base: np.ndarray):
    def cb(event, x, y, flags, _):
        fc = base.copy()
        if event == cv2.EVENT_LBUTTONDOWN:
            state._drawing = True
            state.pt1 = state.pt2 = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state._drawing:
            state.pt2 = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state._drawing = False
            state.pt2 = (x, y)
        if state.pt1 and state.pt2:
            cv2.rectangle(fc, state.pt1, state.pt2, (0, 255, 0), 2)
        state.preview = fc
    return cb


def draw_roi(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Interactive ROI drawing. Returns (x1,y1,x2,y2) or None."""
    state = _RoiState()
    state.preview = frame.copy()
    win = "Draw ROI around needle region  [SPACE/ENTER=confirm  ESC=cancel]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _make_roi_callback(state, frame))

    while True:
        cv2.imshow(win, state.preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and state.pt1 and state.pt2:
            break
        elif key == 27:
            state.pt1 = None
            break

    try:
        cv2.destroyWindow(win); cv2.waitKey(1)
    except Exception:
        pass

    if state.pt1 is None or state.pt2 is None:
        return None
    x1 = min(state.pt1[0], state.pt2[0])
    y1 = min(state.pt1[1], state.pt2[1])
    x2 = max(state.pt1[0], state.pt2[0])
    y2 = max(state.pt1[1], state.pt2[1])
    return (x1, y1, x2, y2) if (x2-x1 > 4 and y2-y1 > 4) else None

# =============================================================================
# INTERACTIVE NEEDLE SELECTION
# =============================================================================

_PALETTE = [
    (0, 165, 255), (255, 80, 80), (80, 255, 80),
    (255, 80, 255), (80, 255, 255), (255, 180, 0),
]


def _draw_needles_overlay(frame, needles, selected, show_debug=False):
    out = frame.copy()
    for i, n in enumerate(needles):
        col = _PALETTE[i % len(_PALETTE)]
        thick = 3 if i in selected else 2
        cv2.drawContours(out, [n["contour"]], -1, col, thick)
        cx, cy = int(n["center"][0]), int(n["center"][1])
        cv2.circle(out, (cx, cy), 5, col, -1)
        cv2.putText(out, f"#{i+1}", (cx+6, cy-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if show_debug:
            # Show both axis endpoints
            for tk in ("tip1", "tip2"):
                tx, ty = int(n[tk][0]), int(n[tk][1])
                cv2.circle(out, (tx, ty), 6, (0, 200, 255), 2)
        if i in selected:
            # Highlight selected with thicker cyan outline
            cv2.drawContours(out, [n["contour"]], -1, (0, 255, 255), 4)
    return out


def select_needles(frame: np.ndarray, needles: list[dict]) -> list[int]:
    """User clicks contours to toggle selection. Returns selected indices."""
    if not needles:
        return []

    selected: set[int] = set()
    click = [None]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            click[0] = (x, y)

    win = (f"Select needles [{len(needles)} detected]  "
           "Click=toggle  SPACE/ENTER=confirm  ESC=none")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    def needle_at(x, y):
        for i, n in enumerate(needles):
            if cv2.pointPolygonTest(n["contour"], (float(x), float(y)), False) >= 0:
                return i
        return None

    while True:
        vis = _draw_needles_overlay(frame, needles, selected, show_debug=True)
        info = f"Selected: {sorted(i+1 for i in selected)}"
        cv2.putText(vis, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF

        if click[0]:
            idx = needle_at(*click[0])
            if idx is not None:
                selected.discard(idx) if idx in selected else selected.add(idx)
            click[0] = None

        if key in (13, 32):
            break
        elif key == 27:
            selected.clear()
            break

    try:
        cv2.destroyWindow(win); cv2.waitKey(1)
    except Exception:
        pass
    return sorted(selected)


def pick_tip(frame: np.ndarray,
             needle: dict,
             needle_idx: int) -> tuple[float, float] | None:
    """Zoom into needle, user clicks the tip. Returns full-frame (x,y)."""
    cnt = needle["contour"]
    bx, by, bw, bh = cv2.boundingRect(cnt)
    pad = 50
    x1 = max(0, bx - pad)
    y1 = max(0, by - pad)
    x2 = bx + bw + pad
    y2 = by + bh + pad

    crop = frame[y1:y2, x1:x2].copy()
    shifted = cnt - np.array([[x1, y1]])
    cv2.drawContours(crop, [shifted], -1, (0, 255, 255), 2)

    # Mark both candidate endpoints
    for tk in ("tip1", "tip2"):
        tx = int(needle[tk][0]) - x1
        ty = int(needle[tk][1]) - y1
        cv2.drawMarker(crop, (tx, ty), (0, 165, 255),
                       cv2.MARKER_CROSS, 20, 2)

    scale  = min(3.0, 1200 / max(crop.shape[1], 1))
    zoomed = cv2.resize(crop, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_LINEAR)

    clicked = [None]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0] = (x / scale + x1, y / scale + y1)

    win = (f"Needle #{needle_idx+1} — click the TIP  "
           "[SPACE/ENTER=confirm  ESC=use auto]")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        disp = zoomed.copy()
        if clicked[0]:
            px = int((clicked[0][0] - x1) * scale)
            py = int((clicked[0][1] - y1) * scale)
            cv2.circle(disp, (px, py), 12, (0, 255, 0), -1)
        cv2.imshow(win, disp)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 32):
            break
        elif key == 27:
            clicked[0] = None
            break

    try:
        cv2.destroyWindow(win); cv2.waitKey(1)
    except Exception:
        pass
    return clicked[0]

# =============================================================================
# OPTICAL FLOW TRACKING
# =============================================================================

def update_tips(prev_gray, curr_gray,
                tip_pts,        # (N,1,2) float32
                init_tips):     # (N,1,2) float32 — reference positions
    if tip_pts.shape[0] == 0:
        return tip_pts, np.array([], dtype=bool)

    new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, tip_pts, None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA,
    )
    valid = status.ravel() == 1

    # Invalidate points that drifted too far from their starting position
    drifts = np.linalg.norm(
        new_pts.reshape(-1, 2) - init_tips.reshape(-1, 2), axis=1
    )
    valid &= drifts < MAX_DRIFT_PX

    return new_pts, valid

# =============================================================================
# MAIN PROCESSING LOOP
# =============================================================================

def process_video(video_path, trackers, output_dir) -> str:
    os.makedirs(output_dir, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"needle_tracks_{ts}.csv")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    voltages     = build_voltage(total_frames)

    print(f"\nVideo  : {video_path}")
    print(f"Frames : {total_frames}  |  FPS: {fps:.2f}")
    print(f"Needles: {len(trackers)}")
    print(f"CSV    : {csv_path}\n")

    n = len(trackers)
    tip_pts  = np.array([[[t["tip_xy"][0], t["tip_xy"][1]]] for t in trackers],
                         dtype=np.float32)
    init_tips = tip_pts.copy()
    lengths   = np.array([t["needle"]["length"] for t in trackers])
    angles    = np.array([t["needle"]["angle"]  for t in trackers])
    active    = np.ones(n, dtype=bool)

    ret, prev_frame = cap.read()
    if not ret:
        raise IOError("Cannot read first frame.")
    prev_gray = to_gray(prev_frame)

    fields = ["frame", "time_s", "voltage_V",
              "needle_id", "tip_x", "tip_y",
              "length_px", "angle_deg", "tracking_ok"]

    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for fi in range(1, total_frames):
            ret, curr_frame = cap.read()
            if not ret:
                break
            curr_gray = to_gray(curr_frame)

            # Optical flow for active tips
            active_idxs = np.where(active)[0]
            if len(active_idxs):
                new_pts, valid = update_tips(
                    prev_gray, curr_gray,
                    tip_pts[active_idxs].reshape(-1, 1, 2),
                    init_tips[active_idxs].reshape(-1, 1, 2),
                )
                for j, idx in enumerate(active_idxs):
                    if valid[j]:
                        tip_pts[idx] = new_pts[j]
                    else:
                        active[idx] = False

            # Periodic re-fit
            if fi % REDETECT_INTERVAL == 0:
                for idx in np.where(active)[0]:
                    result = refit_needle(curr_gray, tip_pts[idx, 0])
                    if result:
                        lengths[idx] = result["length"]
                        angles[idx]  = result["angle"]
                        t1 = np.array(result["tip1"])
                        t2 = np.array(result["tip2"])
                        cur = tip_pts[idx, 0]
                        tip_pts[idx, 0] = (
                            t1 if np.linalg.norm(cur - t1) < np.linalg.norm(cur - t2)
                            else t2
                        )

            # Write rows
            t_s = fi / fps
            v   = voltages[fi]
            for idx in range(n):
                writer.writerow({
                    "frame":       fi,
                    "time_s":      f"{t_s:.4f}",
                    "voltage_V":   f"{v:.4f}",
                    "needle_id":   trackers[idx]["needle_id"],
                    "tip_x":       f"{tip_pts[idx, 0, 0]:.2f}",
                    "tip_y":       f"{tip_pts[idx, 0, 1]:.2f}",
                    "length_px":   f"{lengths[idx]:.2f}",
                    "angle_deg":   f"{angles[idx]:.2f}",
                    "tracking_ok": int(active[idx]),
                })

            if fi % SAVE_INTERVAL == 0:
                fh.flush()
                pct = 100.0 * fi / total_frames
                n_active = active.sum()
                print(f"  {fi:>7}/{total_frames}  {pct:5.1f}%  "
                      f"active: {n_active}/{n}", end="\r")

            prev_gray = curr_gray

    cap.release()
    print(f"\n  Done. {total_frames} frames processed.")
    return csv_path

# =============================================================================
# PLOTTING
# =============================================================================

def _colored_seg(ax, x, y, label, color, lw=1.8):
    fwd = np.gradient(x) >= 0
    start, used = 0, False
    for i in range(1, len(x)):
        if fwd[i] != fwd[start]:
            ax.plot(x[start:i], y[start:i], color=color,
                    linestyle="-" if fwd[start] else "--",
                    linewidth=lw, label=label if not used else None)
            used = True
            start = i
    ax.plot(x[start:], y[start:], color=color,
            linestyle="-" if fwd[start] else "--",
            linewidth=lw, label=label if not used else None)


def _load_csv(csv_path: str) -> dict[int, dict]:
    """
    Read tracking CSV using stdlib csv + numpy only (no pandas required).
    Returns {needle_id: {arrays}} keeping only rows where tracking_ok == 1.
    """
    from collections import defaultdict

    rows = defaultdict(lambda: {
        "voltage": [], "time_s": [],
        "tip_x": [], "tip_y": [],
        "length": [], "angle": [],
    })

    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if int(row["tracking_ok"]) != 1:
                continue
            nid = int(row["needle_id"])
            rows[nid]["voltage"].append(float(row["voltage_V"]))
            rows[nid]["time_s"].append(float(row["time_s"]))
            rows[nid]["tip_x"].append(float(row["tip_x"]))
            rows[nid]["tip_y"].append(float(row["tip_y"]))
            rows[nid]["length"].append(float(row["length_px"]))
            rows[nid]["angle"].append(float(row["angle_deg"]))

    return {
        nid: {k: np.array(v) for k, v in d.items()}
        for nid, d in rows.items()
    }


def plot_results(csv_path: str, output_dir: str):
    """Generate and save all plots from a tracking CSV."""
    data = _load_csv(csv_path)
    if not data:
        print("  No valid tracking rows — nothing to plot.")
        return

    os.makedirs(output_dir, exist_ok=True)
    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    needle_ids = sorted(data.keys())

    # ------------------------------------------------------------------
    # 1. Combined summary: tip_x, tip_y, length — one figure, 3 subplots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for i, nid in enumerate(needle_ids):
        d   = data[nid]
        col = colors[i % len(colors)]
        lbl = f"Needle {nid}"
        _colored_seg(axes[0], d["voltage"], d["tip_x"],   lbl, col)
        _colored_seg(axes[1], d["voltage"], d["tip_y"],   lbl, col)
        _colored_seg(axes[2], d["voltage"], d["length"],  lbl, col)

    axes[0].set_ylabel("Tip X (px)")
    axes[0].set_title("Needle Tracking Summary")
    axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].set_ylabel("Tip Y (px)")
    axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)

    axes[2].set_ylabel("Length (px)")
    axes[2].set_xlabel("Voltage (V)")
    axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)

    fig.tight_layout()
    p = os.path.join(output_dir, f"summary_{ts}.png")
    plt.savefig(p, dpi=300, bbox_inches="tight")
    print(f"  Saved: {p}")
    plt.close()

    # ------------------------------------------------------------------
    # 2. Tip X vs voltage (individual)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, nid in enumerate(needle_ids):
        d = data[nid]
        _colored_seg(ax, d["voltage"], d["tip_x"], f"Needle {nid}",
                     colors[i % len(colors)])
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Tip X (px)")
    ax.set_title("Needle Tip X vs Voltage")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    p = os.path.join(output_dir, f"tip_x_{ts}.png")
    plt.savefig(p, dpi=300); print(f"  Saved: {p}"); plt.close()

    # ------------------------------------------------------------------
    # 3. Tip Y vs voltage
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, nid in enumerate(needle_ids):
        d = data[nid]
        _colored_seg(ax, d["voltage"], d["tip_y"], f"Needle {nid}",
                     colors[i % len(colors)])
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Tip Y (px)")
    ax.set_title("Needle Tip Y vs Voltage")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    p = os.path.join(output_dir, f"tip_y_{ts}.png")
    plt.savefig(p, dpi=300); print(f"  Saved: {p}"); plt.close()

    # ------------------------------------------------------------------
    # 4. Length vs voltage
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, nid in enumerate(needle_ids):
        d = data[nid]
        _colored_seg(ax, d["voltage"], d["length"], f"Needle {nid}",
                     colors[i % len(colors)])
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Length (px)")
    ax.set_title("Needle Length vs Voltage")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    p = os.path.join(output_dir, f"length_{ts}.png")
    plt.savefig(p, dpi=300); print(f"  Saved: {p}"); plt.close()

    # ------------------------------------------------------------------
    # 5. Tip trajectory (X vs Y, coloured by voltage)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = None
    for i, nid in enumerate(needle_ids):
        d = data[nid]
        sc = ax.scatter(d["tip_x"], d["tip_y"],
                        c=d["voltage"], cmap="plasma",
                        s=1, alpha=0.5, label=f"Needle {nid}")
    if sc is not None:
        plt.colorbar(sc, ax=ax, label="Voltage (V)")
    ax.set_xlabel("Tip X (px)"); ax.set_ylabel("Tip Y (px)")
    ax.set_title("Tip Trajectory (coloured by voltage)")
    ax.invert_yaxis()          # image coords: y grows downward
    ax.set_aspect("equal")
    ax.legend(markerscale=8)
    fig.tight_layout()
    p = os.path.join(output_dir, f"trajectory_{ts}.png")
    plt.savefig(p, dpi=300); print(f"  Saved: {p}"); plt.close()

    print(f"  All plots saved to: {output_dir}/")

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "#" * 60)
    print("# NEEDLE DOMAIN TRACKER")
    print("#" * 60)

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found:\n  {VIDEO_PATH}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        raise IOError("Cannot read first frame.")

    # Step 1 — ROI
    print("\nStep 1: Draw a rectangle around the needle region.")
    roi = draw_roi(first_frame)
    if roi is None:
        print("Cancelled."); return
    print(f"  ROI: {roi}")

    # Step 2 — Detect
    print("\nStep 2: Detecting needle candidates…")
    needles = detect_needles(first_frame, roi)
    print(f"  Found {len(needles)} candidate(s).")
    if not needles:
        print(
            "No needles found. Try adjusting:\n"
            "  MIN_NEEDLE_AREA, MAX_NEEDLE_AREA, MIN_ASPECT_RATIO,\n"
            "  SAT_THRESHOLD, or VERTICAL_TOLERANCE_DEG."
        )
        return

    # Step 3 — User confirms
    print("\nStep 3: Click on each needle to track. SPACE/ENTER when done.")
    sel_idxs = select_needles(first_frame, needles)
    if not sel_idxs:
        print("No needles selected."); return
    print(f"  Selected: {[i+1 for i in sel_idxs]}")

    # Step 4 — Pick tips
    print("\nStep 4: Click the TIP of each selected needle.")
    trackers = []
    for order, idx in enumerate(sel_idxs):
        needle = needles[idx]
        tip = pick_tip(first_frame, needle, idx)
        if tip is None:
            # Auto-pick: use the endpoint with smaller y (top = growing tip)
            t1, t2 = needle["tip1"], needle["tip2"]
            tip = t1 if t1[1] < t2[1] else t2
            print(f"  Needle #{idx+1}: auto-tip at ({tip[0]:.0f}, {tip[1]:.0f})")
        else:
            print(f"  Needle #{idx+1}: tip at ({tip[0]:.0f}, {tip[1]:.0f})")
        trackers.append({
            "needle_id": order + 1,
            "tip_xy":    tip,
            "needle":    needle,
        })

    # Step 5 — Track
    print(f"\nStep 5: Tracking {len(trackers)} needle(s)…")
    csv_path = process_video(VIDEO_PATH, trackers, OUTPUT_DIR)

    # Step 6 — Plot
    print("\nStep 6: Generating plots…")
    plot_results(csv_path, OUTPUT_DIR)

    print("\n" + "#" * 60)
    print("# DONE")
    print("#" * 60)
    print(f"\nCSV  : {csv_path}")
    print(f"Plots: {OUTPUT_DIR}/\n")


if __name__ == "__main__":
    main()
