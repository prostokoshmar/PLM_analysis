import cv2
import numpy as np
import matplotlib.pyplot as plt


def smooth_1d(signal: np.ndarray, window_size: int) -> np.ndarray:
    """Simple moving-average smoothing.

    Parameters
    ----------
    signal : np.ndarray, shape (T,)
        Input 1D signal.
    window_size : int
        Size of the moving window (must be >= 1). Higher means more smoothing.
    """

    window_size = int(window_size)
    if window_size <= 1:
        return signal

    # Reflect-pad the signal at both ends to avoid edge artifacts
    pad = window_size // 2
    if pad > 0:
        padded = np.pad(signal, pad_width=pad, mode="reflect")
    else:
        padded = signal

    # Use convolution with a normalized boxcar window
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    smoothed_full = np.convolve(padded, kernel, mode="same")

    # Crop back to original length
    if pad > 0:
        smoothed = smoothed_full[pad:-pad]
    else:
        smoothed = smoothed_full

    return smoothed


def compute_line_intensity_over_time(
    video_path: str,
    n_lines: int = 10,
    line_positions: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute average intensity over time for several horizontal lines.

    Parameters
    ----------
    video_path : str
        Path to grayscale video (e.g. MOV). If the video is RGB,
        it will be converted to grayscale.
    n_lines : int, optional
        Number of horizontal lines to sample, by default 10.
        Ignored if `line_positions` is provided.
    line_positions : list[int] | None, optional
        Explicit y-positions (row indices) of lines to sample.
        If None, they are distributed evenly between 5% and 95%
        of the frame height.

    Returns
    -------
    times : np.ndarray, shape (T,)
        Time (frame index or seconds if FPS is known) for each frame.
    mean_intensities : np.ndarray, shape (n_lines, T)
        Mean intensity along each horizontal line for every frame.
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if frame_count <= 0:
        raise RuntimeError("Video has zero frames or frame count is unknown.")

    # Determine line positions
    if line_positions is None:
        if n_lines <= 0:
            raise ValueError("n_lines must be positive.")
        # Distribute lines between 5% and 95% of height
        y_min = int(0.05 * height)
        y_max = int(0.95 * height)
        if n_lines == 1:
            ys = [height // 2]
        else:
            ys = np.linspace(y_min, y_max, n_lines).astype(int).tolist()
    else:
        ys = [int(y) for y in line_positions if 0 <= int(y) < height]
        if not ys:
            raise ValueError("No valid line positions within frame height.")
        n_lines = len(ys)

    # Prepare storage for intensities
    mean_intensities = np.zeros((n_lines, frame_count), dtype=np.float32)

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

        for i, y in enumerate(ys):
            # Take the row y and average along x
            row = gray[y, :]
            mean_intensities[i, frame_idx] = float(np.mean(row))

        frame_idx += 1
        if frame_idx >= frame_count:
            break

    cap.release()

    # In case actual frames read < reported frame_count
    mean_intensities = mean_intensities[:, :frame_idx]

    if fps and fps > 0:
        times = np.arange(frame_idx, dtype=np.float32) / fps
    else:
        # Fallback to frame index as time
        times = np.arange(frame_idx, dtype=np.float32)

    return times, mean_intensities


def compute_line_edge_measure_over_time(
    video_path: str,
    n_lines: int = 10,
    line_positions: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute edge-strength metric over time for several horizontal lines.

    For each selected horizontal line and each frame, we compute:

        sum(abs(diff(row)))

    where ``row`` is the 1D intensity profile along x. This measures total
    horizontal contrast / edge strength along the line.
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if frame_count <= 0:
        raise RuntimeError("Video has zero frames or frame count is unknown.")

    # Determine line positions (same logic as intensity function)
    if line_positions is None:
        if n_lines <= 0:
            raise ValueError("n_lines must be positive.")
        y_min = int(0.05 * height)
        y_max = int(0.95 * height)
        if n_lines == 1:
            ys = [height // 2]
        else:
            ys = np.linspace(y_min, y_max, n_lines).astype(int).tolist()
    else:
        ys = [int(y) for y in line_positions if 0 <= int(y) < height]
        if not ys:
            raise ValueError("No valid line positions within frame height.")
        n_lines = len(ys)

    edge_measures = np.zeros((n_lines, frame_count), dtype=np.float32)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        for i, y in enumerate(ys):
            row = gray[y, :].astype(np.float32)
            grad = np.diff(row)  # I(x+1) - I(x)
            edge_measures[i, frame_idx] = float(np.sum(np.abs(grad)))

        frame_idx += 1
        if frame_idx >= frame_count:
            break

    cap.release()

    edge_measures = edge_measures[:, :frame_idx]

    if fps and fps > 0:
        times = np.arange(frame_idx, dtype=np.float32) / fps
    else:
        times = np.arange(frame_idx, dtype=np.float32)

    return times, edge_measures


def compute_line_std_over_time(
    video_path: str,
    n_lines: int = 10,
    line_positions: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute standard deviation along each horizontal line over time.

    For each selected horizontal line and each frame, we compute
    the standard deviation of intensities along x (contrast):

        std = row.std()
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if frame_count <= 0:
        raise RuntimeError("Video has zero frames or frame count is unknown.")

    # Determine line positions (same logic as other functions)
    if line_positions is None:
        if n_lines <= 0:
            raise ValueError("n_lines must be positive.")
        y_min = int(0.05 * height)
        y_max = int(0.95 * height)
        if n_lines == 1:
            ys = [height // 2]
        else:
            ys = np.linspace(y_min, y_max, n_lines).astype(int).tolist()
    else:
        ys = [int(y) for y in line_positions if 0 <= int(y) < height]
        if not ys:
            raise ValueError("No valid line positions within frame height.")
        n_lines = len(ys)

    std_values = np.zeros((n_lines, frame_count), dtype=np.float32)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        for i, y in enumerate(ys):
            row = gray[y, :].astype(np.float32)
            std_values[i, frame_idx] = float(row.std())

        frame_idx += 1
        if frame_idx >= frame_count:
            break

    cap.release()

    std_values = std_values[:, :frame_idx]

    if fps and fps > 0:
        times = np.arange(frame_idx, dtype=np.float32) / fps
    else:
        times = np.arange(frame_idx, dtype=np.float32)

    return times, std_values


def plot_line_intensity_over_time(
    x_values: np.ndarray,
    mean_intensities: np.ndarray,
    line_positions: list[int],
    video_path: str,
    enable_smoothing: bool = False,
    smoothing_strength: int = 5,
) -> None:
    """Plot intensity vs. x-axis values for each horizontal line.

    By default we will treat x as voltage, assuming the whole video
    corresponds to a strain cycle 0 -> V_max -> 0.
    """

    n_lines = mean_intensities.shape[0]

    # Optionally smooth signals along the x-axis (per frame/voltage)
    if enable_smoothing and smoothing_strength > 1:
        smoothed = np.zeros_like(mean_intensities)
        for i in range(n_lines):
            smoothed[i] = smooth_1d(mean_intensities[i], smoothing_strength)
        mean_intensities = smoothed

    # Create subplots: one row per line, stacked vertically
    fig, axes = plt.subplots(n_lines, 1, figsize=(10, 3 * n_lines), sharex=True)
    
    # If only one line, axes is not an array, so wrap it
    if n_lines == 1:
        axes = [axes]

    # Use a colormap so we can reuse the exact same colors
    cmap = plt.get_cmap("tab10")
    line_colors = []

    # Plot each line in its own subplot
    for i in range(n_lines):
        color = cmap(i % cmap.N)
        line_colors.append(color)
        
        axes[i].plot(
            x_values,
            mean_intensities[i],
            color=color,
            linewidth=2.5,
            alpha=0.9,
        )
        
        axes[i].set_ylabel("Intensity")
        axes[i].set_title(f"Line y={line_positions[i]}" if i < len(line_positions) else f"Line {i+1}", 
                          fontsize=10)
        axes[i].grid(True, alpha=0.3)

    # Only the bottom subplot gets the x-label
    axes[-1].set_xlabel("Voltage (V)")
    
    fig.suptitle(f"Horizontal line intensities vs. voltage\n{video_path}", fontsize=12)
    fig.tight_layout()

    # Save plot if desired (you can comment this out if not needed)
    fig.savefig("line_intensity_vs_voltage.png", dpi=300)

    plt.show()

    # After plotting, also draw the same-colored lines on a sample frame and save.
    # We reopen the first frame just for visualization.
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return

    # Ensure BGR image for colored overlay
    if frame.ndim == 2:
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 1:
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        vis = frame.copy()

    h, w = vis.shape[:2]

    for i, y in enumerate(line_positions):
        if y < 0 or y >= h:
            continue
        color = line_colors[i]
        # Matplotlib gives RGBA in 0..1; convert to BGR 0..255 for OpenCV
        r, g, b, *_ = color
        bgr = (int(b * 255), int(g * 255), int(r * 255))
        # Make exported sample lines thicker for clearer visibility
        cv2.line(vis, (0, int(y)), (w - 1, int(y)), bgr, thickness=7)

    # Save overlay image for export
    cv2.imwrite("line_positions_overlay.png", vis)


if __name__ == "__main__":
    # Hard-code your video path here (relative or absolute)
    video_path = "LAO_gray_crop_4k_transform_only.mov"

    # Hard-code number of lines here (can change as needed)
    n_lines = 3

    # Optionally, you can hard-code explicit y-positions instead of n_lines
    # e.g. line_positions = [50, 80, 110]
    line_positions = [600, 1200, 1800]  # or None to auto-distribute

    # Choose which metric to compute along each horizontal line:
    #   metric_type = "mean" -> mean intensity
    #   metric_type = "edge" -> sum(abs(diff)) edge strength
    #   metric_type = "std"  -> standard deviation (contrast)
    metric_type = "std"  # change to "edge" or "std" as needed

    if metric_type == "edge":
        times, values = compute_line_edge_measure_over_time(
            video_path=video_path,
            n_lines=n_lines,
            line_positions=line_positions,
        )
    elif metric_type == "std":
        times, values = compute_line_std_over_time(
            video_path=video_path,
            n_lines=n_lines,
            line_positions=line_positions,
        )
    else:  # "mean"
        times, values = compute_line_intensity_over_time(
            video_path=video_path,
            n_lines=n_lines,
            line_positions=line_positions,
        )

    if line_positions is None:
        # Recreate line positions exactly as used in the function
        cap = cv2.VideoCapture(video_path)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if n_lines == 1:
            ys = [height // 2]
        else:
            y_min = int(0.05 * height)
            y_max = int(0.95 * height)
            ys = np.linspace(y_min, y_max, n_lines).astype(int).tolist()
    else:
        ys = [int(y) for y in line_positions]

    # Map the time axis to voltage.
    # Assumption: the whole video is one full cycle 0 -> V_max -> 0.
    # Example: 0 -> 70 V -> 0 (triangular shape in time).
    V_max = 70.0
    n_frames = times.shape[0]

    # Create a triangular voltage waveform over the duration of the video.
    # First half: 0 -> V_max, second half: V_max -> 0.
    if n_frames > 1:
        half = n_frames // 2
        up = np.linspace(0.0, V_max, half, endpoint=False)
        down = np.linspace(V_max, 0.0, n_frames - half)
        voltages = np.concatenate([up, down])
    else:
        voltages = np.array([0.0], dtype=np.float32)

    # Smoothing controls
    # enable_smoothing = False  # set True to turn smoothing on
    # smoothing_strength = 5    # moving-average window size (higher = smoother)
    enable_smoothing = True
    smoothing_strength = 7

    plot_line_intensity_over_time(
        voltages,
        values,
        ys,
        video_path,
        enable_smoothing=enable_smoothing,
        smoothing_strength=smoothing_strength,
    )
