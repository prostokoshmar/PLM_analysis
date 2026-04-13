import cv2
import numpy as np
import matplotlib.pyplot as plt


def smooth_1d(signal: np.ndarray, window_size: int) -> np.ndarray:
    """Simple moving-average smoothing with reflect padding."""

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


def compute_fft_peak_over_time(
    video_path: str,
    freq_min: float | None = None,
    freq_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FFT peak amplitude of vertically-averaged profile for each frame.

    Algorithm per frame:
      1. Convert to grayscale if needed.
      2. Average vertically: profile = frame.mean(axis=0).
      3. Compute 1D FFT along x: fft = rfft(profile).
      4. Within a chosen spatial-frequency range, take the max amplitude.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    freq_min : float | None
        Minimum spatial frequency (in cycles / pixel) to consider.
        If None, defaults to > 0 (skips DC component).
    freq_max : float | None
        Maximum spatial frequency (in cycles / pixel) to consider.
        If None, uses the Nyquist limit.

    Returns
    -------
    times : np.ndarray, shape (T,)
        Time in seconds if FPS known, else frame index.
    peak_amplitudes : np.ndarray, shape (T,)
        Peak FFT magnitude within the selected band for each frame.
    freqs : np.ndarray, shape (N_f,)
        Spatial frequencies (cycles / pixel) corresponding to rfft bins
        for reference.
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0:
        raise RuntimeError("Video width is zero or unknown.")

    # Frequency axis for rfft: frequencies in cycles per pixel
    freqs = np.fft.rfftfreq(width, d=1.0)

    # Determine band indices
    if freq_min is None:
        # Skip DC (0 frequency) by default
        freq_min = freqs[1] if len(freqs) > 1 else 0.0
    if freq_max is None:
        freq_max = freqs[-1]

    band_mask = (freqs >= freq_min) & (freqs <= freq_max)
    if not np.any(band_mask):
        raise ValueError("No FFT bins in the specified frequency band.")

    peak_amplitudes = []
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

        # 1. Vertical average -> 1D profile along x
        profile = gray.mean(axis=0).astype(np.float32)

        # 2. FFT along x
        fft_vals = np.fft.rfft(profile)
        mag = np.abs(fft_vals)

        # 3. Peak amplitude in chosen band
        band_mag = mag[band_mask]
        peak_ampl = float(band_mag.max()) if band_mag.size > 0 else 0.0
        peak_amplitudes.append(peak_ampl)

        frame_idx += 1
        if frame_count > 0 and frame_idx >= frame_count:
            break

    cap.release()

    peak_amplitudes = np.array(peak_amplitudes, dtype=np.float32)

    if fps and fps > 0:
        times = np.arange(len(peak_amplitudes), dtype=np.float32) / fps
    else:
        times = np.arange(len(peak_amplitudes), dtype=np.float32)

    return times, peak_amplitudes, freqs


def plot_peak_amplitude_vs_time(
    times: np.ndarray,
    peak_amplitudes: np.ndarray,
    video_path: str,
) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(times, peak_amplitudes, "-b")
    plt.xlabel("Time (s)" if times.max() > 0 else "Frame index")
    plt.ylabel("FFT peak amplitude (band)")
    plt.title(f"Domain-related FFT peak vs time\n{video_path}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Set your video path here
    video_path = "LAO_gray_crop_4k_transform_only.mov"

    # Choose spatial-frequency band (cycles / pixel) for your domain spacing
    # Example: domains ~100–300 px wide => freq ~ 1/300 .. 1/100
    freq_min = 1.0 / 300.0
    freq_max = 1.0 / 100.0

    times, peak_amplitudes, freqs = compute_fft_peak_over_time(
        video_path=video_path,
        freq_min=freq_min,
        freq_max=freq_max,
    )

    # Map frames to voltage: 0 -> 70 V -> 0 over full video
    V_max = 70.0
    n_frames = peak_amplitudes.shape[0]

    if n_frames > 1:
        half = n_frames // 2
        up = np.linspace(0.0, V_max, half, endpoint=False)
        down = np.linspace(V_max, 0.0, n_frames - half)
        voltages = np.concatenate([up, down])
    else:
        voltages = np.array([0.0], dtype=np.float32)

    # Smoothing controls for final curve
    enable_smoothing = True   # set False to disable
    smoothing_strength = 7    # moving-average window size

    if enable_smoothing and smoothing_strength > 1:
        peak_plot = smooth_1d(peak_amplitudes, smoothing_strength)
    else:
        peak_plot = peak_amplitudes

    plt.figure(figsize=(10, 4))
    plt.plot(
        voltages,
        peak_plot,
        color="red",      # or "blue", "green", etc.
        linewidth=2.5,    # thicker line
    )
    plt.xlabel("Voltage (V)")
    plt.ylabel("FFT peak amplitude (domain band)")
    plt.title(f"Domain-related FFT peak vs voltage\n{video_path}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
