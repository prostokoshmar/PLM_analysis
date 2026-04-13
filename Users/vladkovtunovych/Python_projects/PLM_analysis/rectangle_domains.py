import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
from pathlib import Path
import sys
import time


def smooth_1d(signal: np.ndarray, window_size: int) -> np.ndarray:
    """Simple moving-average smoothing with reflect padding at edges."""

    window_size = int(window_size)
    if window_size <= 1:
        return signal

    pad = window_size // 2
    if pad > 0:
        padded = np.pad(signal, pad_width=pad, mode="reflect")
    else:
        padded = signal

    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    smoothed_full = np.convolve(padded, kernel, mode="same")

    if pad > 0:
        smoothed = smoothed_full[pad:-pad]
    else:
        smoothed = smoothed_full

    return smoothed


# Global variables for ROI selection
roi_top_left = None
roi_bottom_right = None
selecting = False
preview_frame = None
ROI_LIBRARY_PATH = "saved_rois.json"


def load_saved_rois(json_path: str) -> list[dict]:
    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Warning: could not load ROI file ({exc}). Starting with empty list.")
        return []

    rois = data if isinstance(data, list) else data.get("rois", [])
    filtered = []
    for entry in rois:
        coords = entry.get("coords") if isinstance(entry, dict) else None
        if coords and len(coords) == 4:
            filtered.append({
                "name": entry.get("name", f"ROI {len(filtered)+1}"),
                "coords": list(map(int, coords)),
            })
    return filtered


def save_rois(json_path: str, rois: list[dict]):
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"rois": rois}, f, indent=2)
    except OSError as exc:
        print(f"Warning: failed to save ROIs: {exc}")


def mouse_callback(event, x, y, flags, param):
    global roi_top_left, roi_bottom_right, selecting, preview_frame

    frame = param
    if frame is None:
        return

    frame_copy = frame.copy()

    if event == cv2.EVENT_LBUTTONDOWN:
        selecting = True
        roi_top_left = (x, y)
        roi_bottom_right = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and selecting:
        roi_bottom_right = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        selecting = False
        roi_bottom_right = (x, y)

    # Draw current rectangle if defined
    if roi_top_left is not None and roi_bottom_right is not None:
        cv2.rectangle(frame_copy, roi_top_left, roi_bottom_right, (0, 255, 0), 2)

    preview_frame = frame_copy


def select_roi_from_video(video_path: str):
    """Open first frame of video and let user draw a rectangle ROI.

    Left click and drag to define rectangle. Release to finish.
    Press ENTER or SPACE to confirm, or 'c' to clear and re-select.
    Press 'q' or ESC to cancel and exit.

    Returns
    -------
    (x1, y1, x2, y2) : tuple[int, int, int, int] or None
        Coordinates of selected ROI in pixel coordinates (inclusive of top-left,
        exclusive of bottom-right). Returns None if cancelled.
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Could not read first frame from video.")

    # Convert to displayable BGR if grayscale
    if frame.ndim == 2:
        disp_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 1:
        disp_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        disp_frame = frame.copy()

    global roi_top_left, roi_bottom_right, selecting, preview_frame
    roi_top_left = None
    roi_bottom_right = None
    selecting = False
    preview_frame = disp_frame.copy()

    window_name = "Select ROI (rectangle)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback, disp_frame)

    print("Draw rectangle with mouse. Press SPACE/ENTER to confirm, 'c' to clear, 'q' to quit.")

    while True:
        cv2.imshow(window_name, preview_frame)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):  # ENTER or SPACE
            if roi_top_left is not None and roi_bottom_right is not None:
                break
        elif key in (ord("c"), ord("C")):
            roi_top_left = None
            roi_bottom_right = None
            preview_frame = disp_frame.copy()
        elif key in (ord("q"), 27):  # q or ESC
            roi_top_left = None
            roi_bottom_right = None
            break

    # Simplified cleanup to prevent freezing
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except:
        pass

    if roi_top_left is None or roi_bottom_right is None:
        return None

    x1 = min(roi_top_left[0], roi_bottom_right[0])
    y1 = min(roi_top_left[1], roi_bottom_right[1])
    x2 = max(roi_top_left[0], roi_bottom_right[0])
    y2 = max(roi_top_left[1], roi_bottom_right[1])

    return x1, y1, x2, y2


def select_multiple_rois_from_video(video_path: str) -> list[tuple[int, int, int, int]]:
    """Collect multiple ROIs by repeatedly calling select_roi_from_video."""

    rois: list[tuple[int, int, int, int]] = []

    print("\nMulti-ROI selection. After each ROI confirm, answer the prompt in the terminal.")
    while True:
        roi = select_roi_from_video(video_path)
        if roi is None:
            if not rois:
                print("No ROI selected.")
            break

        rois.append(roi)
        print(f"Added ROI #{len(rois)}: {roi}")
        resp = input("Add another ROI? [y/N]: ").strip().lower()
        if resp not in ("y", "yes"):
            break

    return rois


def manage_roi_library(video_path: str, json_path: str = ROI_LIBRARY_PATH) -> list[tuple[int, int, int, int]]:
    """Provide a simple CLI to manage ROI definitions stored in JSON."""

    rois = load_saved_rois(json_path)

    def list_rois():
        if not rois:
            print("No saved ROIs yet.")
        else:
            print("Saved ROIs:")
            for idx, entry in enumerate(rois, start=1):
                x1, y1, x2, y2 = entry["coords"]
                print(f"  [{idx}] {entry['name']}: ({x1}, {y1}) -> ({x2}, {y2})")

    while True:
        print("\nROI Manager")
        list_rois()
        print("Options:")
        print("  1) Use ROIs for analysis")
        print("  2) Add new ROI")
        print("  3) Edit existing ROI")
        print("  4) Delete ROI")
        print("  5) Rename ROI")
        print("  0) Cancel")
        choice = input("Select option: ").strip()

        if choice == "1":
            if not rois:
                print("No ROIs available. Add one first.")
                continue
            selection = input(
                "Enter ROI indices to include (comma-separated, blank = all): "
            ).strip()
            if not selection:
                chosen = rois
            else:
                idxs = []
                for token in selection.split(','):
                    token = token.strip()
                    if not token:
                        continue
                    try:
                        idx = int(token)
                    except ValueError:
                        print(f"Invalid index '{token}'. Skipping.")
                        continue
                    if 1 <= idx <= len(rois):
                        idxs.append(idx - 1)
                    else:
                        print(f"Index {idx} out of range.")
                if not idxs:
                    print("No valid indices selected.")
                    continue
                chosen = [rois[i] for i in idxs]
            return [tuple(entry["coords"]) for entry in chosen]

        if choice == "2":
            roi = select_roi_from_video(video_path)
            if roi is None:
                print("ROI selection cancelled.")
                continue
            default_name = f"ROI {len(rois)+1}"
            name = input(f"Name for new ROI [{default_name}]: ").strip() or default_name
            rois.append({"name": name, "coords": list(map(int, roi))})
            save_rois(json_path, rois)
            print(f"Saved ROI '{name}'.")
            continue

        if choice == "3":
            if not rois:
                print("No ROIs to edit.")
                continue
            idx = input("Enter ROI index to reselect: ").strip()
            if not idx.isdigit():
                print("Invalid index.")
                continue
            idx = int(idx) - 1
            if not (0 <= idx < len(rois)):
                print("Index out of range.")
                continue
            roi = select_roi_from_video(video_path)
            if roi is None:
                print("ROI selection cancelled.")
                continue
            rois[idx]["coords"] = list(map(int, roi))
            save_rois(json_path, rois)
            print(f"Updated ROI '{rois[idx]['name']}'.")
            continue

        if choice == "4":
            if not rois:
                print("No ROIs to delete.")
                continue
            idx = input("Enter ROI index to delete: ").strip()
            if not idx.isdigit():
                print("Invalid index.")
                continue
            idx = int(idx) - 1
            if not (0 <= idx < len(rois)):
                print("Index out of range.")
                continue
            removed = rois.pop(idx)
            save_rois(json_path, rois)
            print(f"Deleted ROI '{removed['name']}'.")
            continue

        if choice == "5":
            if not rois:
                print("No ROIs to rename.")
                continue
            idx = input("Enter ROI index to rename: ").strip()
            if not idx.isdigit():
                print("Invalid index.")
                continue
            idx = int(idx) - 1
            if not (0 <= idx < len(rois)):
                print("Index out of range.")
                continue
            new_name = input(f"New name for ROI '{rois[idx]['name']}': ").strip()
            if not new_name:
                print("Name cannot be empty.")
                continue
            rois[idx]["name"] = new_name
            save_rois(json_path, rois)
            print("Name updated.")
            continue

        if choice == "0":
            return []

        print("Unknown option. Try again.")

def track_roi_intensity(video_path: str, roi: tuple[int, int, int, int]):
    """Track both mean and std inside a rectangular ROI over time.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    roi : (x1, y1, x2, y2)
        Rectangle coordinates.

    Returns
    -------
    times : np.ndarray, shape (T,)
        Frame index or time in seconds.
    mean_intensities : np.ndarray, shape (T,)
        Mean intensity inside the ROI for each frame.
    std_intensities : np.ndarray, shape (T,)
        Standard deviation inside the ROI for each frame.
    """

    x1, y1, x2, y2 = roi

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    mean_vals = []
    std_vals = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale if needed
        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # Clip ROI to frame bounds
        h, w = gray.shape[:2]
        x1_c = max(0, min(w, x1))
        x2_c = max(0, min(w, x2))
        y1_c = max(0, min(h, y1))
        y2_c = max(0, min(h, y2))

        if x2_c <= x1_c or y2_c <= y1_c:
            mean_vals.append(np.nan)
            std_vals.append(np.nan)
        else:
            patch = gray[y1_c:y2_c, x1_c:x2_c]
            mean_vals.append(float(patch.mean()))
            std_vals.append(float(patch.std()))

        frame_idx += 1

    cap.release()

    mean_intensities = np.array(mean_vals, dtype=np.float32)
    std_intensities = np.array(std_vals, dtype=np.float32)

    # Use simple frame index as time base; mapping to voltage
    # will be done separately.
    times = np.arange(len(mean_intensities), dtype=np.float32)

    return times, mean_intensities, std_intensities


def track_multiple_roi_intensity(
    video_path: str,
    rois: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track mean/std intensity for several ROIs in one pass."""

    if not rois:
        raise ValueError("No ROIs provided for tracking.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    num_rois = len(rois)
    mean_vals = [[] for _ in range(num_rois)]
    std_vals = [[] for _ in range(num_rois)]
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        h, w = gray.shape[:2]

        for idx, roi in enumerate(rois):
            x1, y1, x2, y2 = roi
            x1_c = max(0, min(w, x1))
            x2_c = max(0, min(w, x2))
            y1_c = max(0, min(h, y1))
            y2_c = max(0, min(h, y2))

            if x2_c <= x1_c or y2_c <= y1_c:
                mean_vals[idx].append(np.nan)
                std_vals[idx].append(np.nan)
            else:
                patch = gray[y1_c:y2_c, x1_c:x2_c]
                mean_vals[idx].append(float(patch.mean()))
                std_vals[idx].append(float(patch.std()))

        frame_idx += 1

    cap.release()

    times = np.arange(frame_idx, dtype=np.float32)
    mean_intensities = np.array(mean_vals, dtype=np.float32)
    std_intensities = np.array(std_vals, dtype=np.float32)

    return times, mean_intensities, std_intensities


def get_first_frame(video_path: str) -> np.ndarray:
    """Extract first frame from video for ROI visualization."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Could not read first frame from video.")
    
    # Convert to grayscale for display
    if frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    return gray


def create_video_with_rois(
    video_path: str,
    rois: list[tuple[int, int, int, int]],
    output_path: str = None,
    codec: str = 'avc1',
    color: tuple = (0, 255, 0),
    thickness: int = 2
):
    """
    Create a new video with ROIs drawn on each frame.
    
    Parameters
    ----------
    video_path : str
        Path to input video
    rois : list of tuples
        List of ROI coordinates (x1, y1, x2, y2) - corner format
    output_path : str, optional
        Output video path. If None, auto-generates name.
    codec : str
        FourCC codec code (default: 'avc1' for .mov)
    color : tuple
        RGB color for ROI rectangles (default: green)
    thickness : int
        Line thickness for rectangles (default: 2)
    """
    print(f"\\n{'='*60}")
    print(f"Creating video with ROIs overlay")
    print(f"{'='*60}")
    
    # Open input video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Input video: {video_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  ROIs to overlay: {len(rois)}")
    
    # Generate output path if not provided
    if output_path is None:
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"video_with_rois_{timestamp}.mov")
    
    print(f"Output video: {output_path}")
    
    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise IOError(f"Cannot create output video: {output_path}")
    
    # Process each frame
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Draw all ROIs on frame
        for idx, (x1, y1, x2, y2) in enumerate(rois, 1):
            # Draw rectangle (ROIs are stored as corner coordinates)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Add ROI label
            label = f"ROI {idx}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_y = y1 - 10 if y1 - 10 > label_size[1] else y2 + 20
            
            # Background for text
            cv2.rectangle(
                frame,
                (x1, label_y - label_size[1] - 4),
                (x1 + label_size[0] + 4, label_y + 4),
                (0, 0, 0),
                -1
            )
            
            # Text
            cv2.putText(
                frame,
                label,
                (x1 + 2, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        
        # Write frame
        out.write(frame)
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames...", end='\\r')
    
    print(f"  Processed {frame_idx}/{total_frames} frames... Done!")
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\\n✓ Video with ROIs saved to: {output_path}")
    print(f"{'='*60}\\n")
    
    return output_path


def plot_cv(
    x_values: np.ndarray,
    mean_intensities: np.ndarray,
    std_intensities: np.ndarray,
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    """Plot Coefficient of Variation (CV = STD/Mean) to normalize texture changes."""
    # Calculate CV = STD/Mean, avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        cv = np.where(mean_intensities > 1e-6, std_intensities / mean_intensities, 0)
    
    # Apply smoothing if enabled
    if enable_smoothing and smoothing_strength > 1:
        cv_plot = smooth_1d(cv, smoothing_strength)
    else:
        cv_plot = cv

    # Determine sweep direction per sample
    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0

    def plot_colored_segments(ax, x, y, label_base):
        color_map = {True: ("blue", f"{label_base} (Forward)"), False: ("red", f"{label_base} (Backward)")}
        start = 0
        current = forward_mask[0]
        used_label = {True: False, False: False}

        for idx in range(1, len(x)):
            if forward_mask[idx] != current:
                color, label = color_map[current]
                ax.plot(
                    x[start:idx],
                    y[start:idx],
                    color=color,
                    linewidth=2.5,
                    label=label if not used_label[current] else None,
                )
                used_label[current] = True
                start = idx
                current = forward_mask[idx]

        color, label = color_map[current]
        ax.plot(
            x[start:],
            y[start:],
            color=color,
            linewidth=2.5,
            label=label if not used_label[current] else None,
        )

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    plot_colored_segments(ax, x_values, cv_plot, "CV")
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Coefficient of Variation (CV = STD/Mean)")
    ax.set_title("Coefficient of Variation (Normalized Texture)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    
    # Save to output folder with timestamp
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"cv_averaged_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    plt.show()


def plot_intensity(
    x_values: np.ndarray,
    mean_intensities: np.ndarray,
    std_intensities: np.ndarray,
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    # Apply smoothing if enabled
    if enable_smoothing and smoothing_strength > 1:
        mean_plot = smooth_1d(mean_intensities, smoothing_strength)
        std_plot = smooth_1d(std_intensities, smoothing_strength)
    else:
        mean_plot = mean_intensities
        std_plot = std_intensities

    # Determine sweep direction per sample
    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0  # True where voltage ramps up

    def plot_colored_segments(ax, x, y, label_base):
        color_map = {True: ("blue", f"{label_base} (Forward)"), False: ("red", f"{label_base} (Backward)")}
        start = 0
        current = forward_mask[0]
        used_label = {True: False, False: False}

        for idx in range(1, len(x)):
            if forward_mask[idx] != current:
                color, label = color_map[current]
                ax.plot(
                    x[start:idx],
                    y[start:idx],
                    color=color,
                    linewidth=2.5,
                    label=label if not used_label[current] else None,
                )
                used_label[current] = True
                start = idx
                current = forward_mask[idx]

        # plot last segment
        color, label = color_map[current]
        ax.plot(
            x[start:],
            y[start:],
            color=color,
            linewidth=2.5,
            label=label if not used_label[current] else None,
        )

    # Create two subplots: top for mean, bottom for std
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Plot mean intensity with direction-aware coloring
    plot_colored_segments(ax1, x_values, mean_plot, "Mean")
    ax1.set_ylabel("Mean Intensity")
    ax1.set_title("Mean Intensity")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot std deviation similarly
    plot_colored_segments(ax2, x_values, std_plot, "Std")
    ax2.set_xlabel("Voltage (V)")
    ax2.set_ylabel("Intensity")
    ax2.set_title("Std Deviation")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    
    # Save to output folder with timestamp
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"intensity_averaged_{timestamp}.png")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    plt.show()


def plot_cv_separate_rois(
    x_values: np.ndarray,
    mean_matrix: np.ndarray,
    std_matrix: np.ndarray,
    rois: list[tuple[int, int, int, int]],
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    """Plot CV for each ROI separately with location preview."""
    n_rois = len(rois)
    if n_rois == 0:
        print("No ROIs to plot.")
        return
    
    first_frame = get_first_frame(video_path)
    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0
    
    def plot_colored_segments(ax, x, y, label_base):
        color_map = {True: ("blue", f"{label_base} (Forward)"), False: ("red", f"{label_base} (Backward)")}
        start = 0
        current = forward_mask[0]
        used_label = {True: False, False: False}

        for idx in range(1, len(x)):
            if forward_mask[idx] != current:
                color, label = color_map[current]
                ax.plot(
                    x[start:idx],
                    y[start:idx],
                    color=color,
                    linewidth=2.0,
                    label=label if not used_label[current] else None,
                )
                used_label[current] = True
                start = idx
                current = forward_mask[idx]

        color, label = color_map[current]
        ax.plot(
            x[start:],
            y[start:],
            color=color,
            linewidth=2.0,
            label=label if not used_label[current] else None,
        )
    
    fig = plt.figure(figsize=(11, 4 * n_rois))
    
    for roi_idx in range(n_rois):
        x1, y1, x2, y2 = rois[roi_idx]
        mean_intensities = mean_matrix[roi_idx]
        std_intensities = std_matrix[roi_idx]
        
        # Calculate CV = STD/Mean
        with np.errstate(divide='ignore', invalid='ignore'):
            cv = np.where(mean_intensities > 1e-6, std_intensities / mean_intensities, 0)
        
        # Apply smoothing if enabled
        if enable_smoothing and smoothing_strength > 1:
            cv_plot = smooth_1d(cv, smoothing_strength)
        else:
            cv_plot = cv
        
        # Create frame copy with ROI highlighted
        frame_with_roi = first_frame.copy()
        if frame_with_roi.ndim == 2:
            frame_with_roi = cv2.cvtColor(frame_with_roi, cv2.COLOR_GRAY2RGB)
        
        cv2.rectangle(frame_with_roi, (x1, y1), (x2, y2), (0, 255, 0), 5)
        cv2.putText(frame_with_roi, f"ROI {roi_idx + 1}", (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 3)
        
        # Left: ROI location
        ax_loc = plt.subplot(n_rois, 2, roi_idx * 2 + 1)
        ax_loc.imshow(frame_with_roi, cmap='gray')
        ax_loc.set_title(f"ROI {roi_idx + 1} Location")
        ax_loc.axis('off')
        
        # Right: CV
        ax_cv = plt.subplot(n_rois, 2, roi_idx * 2 + 2)
        plot_colored_segments(ax_cv, x_values, cv_plot, "CV")
        ax_cv.set_ylabel("CV (STD/Mean)")
        ax_cv.set_title(f"ROI {roi_idx + 1} - Coefficient of Variation")
        ax_cv.grid(True, alpha=0.3)
        ax_cv.legend(fontsize=8)
        if roi_idx == n_rois - 1:
            ax_cv.set_xlabel("Voltage (V)")
    
    fig.tight_layout()
    
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"cv_separate_rois_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    plt.show()


def plot_intensity_separate_rois(
    x_values: np.ndarray,
    mean_matrix: np.ndarray,
    std_matrix: np.ndarray,
    rois: list[tuple[int, int, int, int]],
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    """Plot each ROI on separate plots with location preview on left.
    
    Parameters
    ----------
    x_values : np.ndarray
        X-axis values (e.g., voltages or frame indices).
    mean_matrix : np.ndarray, shape (n_rois, n_frames)
        Mean intensities for each ROI.
    std_matrix : np.ndarray, shape (n_rois, n_frames)
        Standard deviation intensities for each ROI.
    rois : list of (x1, y1, x2, y2)
        ROI coordinates.
    video_path : str
        Path to video file.
    enable_smoothing : bool
        Whether to smooth the signals.
    smoothing_strength : int
        Window size for smoothing.
    """
    n_rois = len(rois)
    if n_rois == 0:
        print("No ROIs to plot.")
        return
    
    # Get first frame for ROI location visualization
    first_frame = get_first_frame(video_path)
    
    # Determine sweep direction per sample
    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0
    
    def plot_colored_segments(ax, x, y, label_base):
        color_map = {True: ("blue", f"{label_base} (Forward)"), False: ("red", f"{label_base} (Backward)")}
        start = 0
        current = forward_mask[0]
        used_label = {True: False, False: False}

        for idx in range(1, len(x)):
            if forward_mask[idx] != current:
                color, label = color_map[current]
                ax.plot(
                    x[start:idx],
                    y[start:idx],
                    color=color,
                    linewidth=2.0,
                    label=label if not used_label[current] else None,
                )
                used_label[current] = True
                start = idx
                current = forward_mask[idx]

        # plot last segment
        color, label = color_map[current]
        ax.plot(
            x[start:],
            y[start:],
            color=color,
            linewidth=2.0,
            label=label if not used_label[current] else None,
        )
    
    # Create figure with subplots: 3 columns per ROI (location, mean, std)
    fig = plt.figure(figsize=(16, 4 * n_rois))
    
    for roi_idx in range(n_rois):
        x1, y1, x2, y2 = rois[roi_idx]
        mean_intensities = mean_matrix[roi_idx]
        std_intensities = std_matrix[roi_idx]
        
        # Apply smoothing if enabled
        if enable_smoothing and smoothing_strength > 1:
            mean_plot = smooth_1d(mean_intensities, smoothing_strength)
            std_plot = smooth_1d(std_intensities, smoothing_strength)
        else:
            mean_plot = mean_intensities
            std_plot = std_intensities
        
        # Create frame copy with ROI highlighted
        frame_with_roi = first_frame.copy()
        if frame_with_roi.ndim == 2:
            frame_with_roi = cv2.cvtColor(frame_with_roi, cv2.COLOR_GRAY2RGB)
        
        # Draw rectangle on frame with thicker line
        cv2.rectangle(frame_with_roi, (x1, y1), (x2, y2), (0, 255, 0), 10)
        # Add ROI number text
        cv2.putText(frame_with_roi, f"ROI {roi_idx + 1}", (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 6)
        
        # Left: ROI location
        ax_loc = plt.subplot(n_rois, 3, roi_idx * 3 + 1)
        ax_loc.imshow(frame_with_roi, cmap='gray')
        ax_loc.set_title(f"ROI {roi_idx + 1} Location")
        ax_loc.axis('off')
        
        # Middle: Mean intensity
        ax_mean = plt.subplot(n_rois, 3, roi_idx * 3 + 2)
        plot_colored_segments(ax_mean, x_values, mean_plot, "Mean")
        ax_mean.set_ylabel("Mean Intensity")
        ax_mean.set_title(f"ROI {roi_idx + 1} - Mean Intensity")
        ax_mean.grid(True, alpha=0.3)
        ax_mean.legend(fontsize=8)
        if roi_idx == n_rois - 1:
            ax_mean.set_xlabel("Voltage (V)")
        
        # Right: Std deviation
        ax_std = plt.subplot(n_rois, 3, roi_idx * 3 + 3)
        plot_colored_segments(ax_std, x_values, std_plot, "Std")
        ax_std.set_ylabel("Std Intensity")
        ax_std.set_title(f"ROI {roi_idx + 1} - Std Deviation")
        ax_std.grid(True, alpha=0.3)
        ax_std.legend(fontsize=8)
        if roi_idx == n_rois - 1:
            ax_std.set_xlabel("Voltage (V)")
    
    fig.tight_layout()
    
    # Save to output folder with timestamp
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"intensity_separate_rois_{timestamp}.png")
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    plt.show()


def plot_std_sum(
    x_values: np.ndarray,
    std_matrix: np.ndarray,
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    """Plot the sum of std intensities across all ROIs as a single signal."""
    summed_std = np.nansum(std_matrix, axis=0)

    if enable_smoothing and smoothing_strength > 1:
        std_plot = smooth_1d(summed_std, smoothing_strength)
    else:
        std_plot = summed_std

    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0

    def plot_colored_segments(ax, x, y, label_base):
        color_map = {True: ("blue", f"{label_base} (Forward)"), False: ("red", f"{label_base} (Backward)")}
        start = 0
        current = forward_mask[0]
        used_label = {True: False, False: False}

        for idx in range(1, len(x)):
            if forward_mask[idx] != current:
                color, label = color_map[current]
                ax.plot(
                    x[start:idx], y[start:idx],
                    color=color, linewidth=2.5,
                    label=label if not used_label[current] else None,
                )
                used_label[current] = True
                start = idx
                current = forward_mask[idx]

        color, label = color_map[current]
        ax.plot(
            x[start:], y[start:],
            color=color, linewidth=2.5,
            label=label if not used_label[current] else None,
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    plot_colored_segments(ax, x_values, std_plot, "Sum Std")
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Sum of Std Intensity")
    ax.set_title(f"Sum of Std – All ROIs ({std_matrix.shape[0]} ROIs)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"std_sum_all_rois_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")

    plt.show()


def plot_std_all_rois(
    x_values: np.ndarray,
    std_matrix: np.ndarray,
    rois: list[tuple[int, int, int, int]],
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
):
    """Plot the std intensity of every ROI overlaid on a single axes.

    Each ROI gets its own colour. Forward sweep segments are drawn as solid
    lines; backward sweep segments as dashed lines.

    Parameters
    ----------
    x_values : np.ndarray
        X-axis values (voltages or frame indices).
    std_matrix : np.ndarray, shape (n_rois, n_frames)
        Standard deviation intensities for each ROI.
    rois : list of (x1, y1, x2, y2)
        ROI coordinates (used only for labels).
    video_path : str
        Path to video file (used for figure title).
    enable_smoothing : bool
        Whether to apply moving-average smoothing.
    smoothing_strength : int
        Window size for smoothing.
    """
    n_rois = len(rois)
    if n_rois == 0:
        print("No ROIs to plot.")
        return

    voltage_step = np.gradient(x_values)
    forward_mask = voltage_step >= 0

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for roi_idx in range(n_rois):
        std_raw = std_matrix[roi_idx]
        if enable_smoothing and smoothing_strength > 1:
            std_plot = smooth_1d(std_raw, smoothing_strength)
        else:
            std_plot = std_raw

        color = colors[roi_idx % len(colors)]
        label = f"ROI {roi_idx + 1}"

        # Split into continuous forward / backward segments and plot
        start = 0
        current_fwd = forward_mask[0]
        used_label = False

        for idx in range(1, len(x_values)):
            if forward_mask[idx] != current_fwd:
                linestyle = "-" if current_fwd else "--"
                ax.plot(
                    x_values[start:idx],
                    std_plot[start:idx],
                    color=color,
                    linestyle=linestyle,
                    linewidth=2.0,
                    label=label if not used_label else None,
                )
                used_label = True
                start = idx
                current_fwd = forward_mask[idx]

        linestyle = "-" if current_fwd else "--"
        ax.plot(
            x_values[start:],
            std_plot[start:],
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
            label=label if not used_label else None,
        )

    # Add a legend entry explaining line style
    from matplotlib.lines import Line2D
    style_handles = [
        Line2D([0], [0], color="gray", linestyle="-", linewidth=2, label="Forward"),
        Line2D([0], [0], color="gray", linestyle="--", linewidth=2, label="Backward"),
    ]
    first_legend = ax.legend(loc="upper left", fontsize=9)
    ax.add_artist(first_legend)
    ax.legend(handles=style_handles, loc="upper right", fontsize=9)

    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Std Intensity")
    ax.set_title("Std Deviation – All ROIs")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"std_all_rois_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    # Set your video path here
    video_path = "output/LAO_enhanced_domains.mov"  # change to your file name if needed

    rois = manage_roi_library(video_path)
    if not rois:
        print("ROI selection cancelled.")
    else:
        print(f"Selected {len(rois)} ROI(s).")
        for idx, roi in enumerate(rois, start=1):
            print(f"  ROI #{idx}: {roi}")

        times, mean_matrix, std_matrix = track_multiple_roi_intensity(video_path, rois)
        
        # Map frame index axis to voltage 0 -> V_max -> 0 over the full video.
        V_max = 70.0
        n_frames = times.shape[0]

        if n_frames > 1:
            half = n_frames // 2
            up = np.linspace(0.0, V_max, half, endpoint=False)
            down = np.linspace(V_max, 0.0, n_frames - half)
            voltages = np.concatenate([up, down])
        else:
            voltages = np.array([0.0], dtype=np.float32)

        # Smoothing controls
        enable_smoothing = True   # set to False to disable
        smoothing_strength = 5    # window size, higher = smoother
        
        # Ask user which plotting mode to use
        print("\nPlotting options:")
        print("  1) Average all ROIs (single plot)")
        print("  2) Sum all ROIs (single plot)")
        print("  3) Separate plot for each ROI with location preview")
        print("  4) Coefficient of Variation (CV = STD/Mean) - Average all ROIs")
        print("  5) Coefficient of Variation (CV = STD/Mean) - Separate ROIs")
        print("  6) Create video with ROIs overlay")
        print("  7) Std of all ROIs (overlay)")
        print("  8) Sum of all ROIs std (single plot)")
        plot_choice = input("Select plotting mode [1/2/3/4/5/6/7/8]: ").strip()
        
        if plot_choice == "8":
            # Sum std across all ROIs and plot as a single signal
            plot_std_sum(
                voltages,
                std_matrix,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        elif plot_choice == "7":
            # Plot std of all ROIs overlaid
            plot_std_all_rois(
                voltages,
                std_matrix,
                rois,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        elif plot_choice == "6":
            # Create video with ROIs overlay
            create_video_with_rois(video_path, rois)
        elif plot_choice == "5":
            # Plot CV for each ROI separately
            plot_cv_separate_rois(
                voltages,
                mean_matrix,
                std_matrix,
                rois,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        elif plot_choice == "4":
            # Plot CV averaged across all ROIs
            mean_intensities = np.nanmean(mean_matrix, axis=0)
            std_intensities = np.nanmean(std_matrix, axis=0)
            
            plot_cv(
                voltages,
                mean_intensities,
                std_intensities,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        elif plot_choice == "3":
            # Plot each ROI separately with location preview
            plot_intensity_separate_rois(
                voltages,
                mean_matrix,
                std_matrix,
                rois,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        elif plot_choice == "2":
            # Sum all ROIs and plot together
            mean_intensities = np.nansum(mean_matrix, axis=0)
            std_intensities = np.nansum(std_matrix, axis=0)
            
            plot_intensity(
                voltages,
                mean_intensities,
                std_intensities,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
        else:
            # Default: average all ROIs and plot together
            mean_intensities = np.nanmean(mean_matrix, axis=0)
            std_intensities = np.nanmean(std_matrix, axis=0)
            
            plot_intensity(
                voltages,
                mean_intensities,
                std_intensities,
                video_path,
                enable_smoothing=enable_smoothing,
                smoothing_strength=smoothing_strength,
            )
