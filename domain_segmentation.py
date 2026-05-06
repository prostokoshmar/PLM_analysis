import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import os
from PIL import Image


# Global variables for ROI selection
roi_top_left = None
roi_bottom_right = None
selecting = False
preview_frame = None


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

    cv2.destroyWindow(window_name)

    if roi_top_left is None or roi_bottom_right is None:
        return None

    x1 = min(roi_top_left[0], roi_bottom_right[0])
    y1 = min(roi_top_left[1], roi_bottom_right[1])
    x2 = max(roi_top_left[0], roi_bottom_right[0])
    y2 = max(roi_top_left[1], roi_bottom_right[1])

    return x1, y1, x2, y2


def normalize_intensity_to_range(frame: np.ndarray, vmin: float = -1.0, vmax: float = 1.0) -> np.ndarray:
    """
    Normalize frame intensities to a specified range (default -1 to 1).
    
    Parameters
    ----------
    frame : np.ndarray
        Input grayscale frame.
    vmin : float
        Minimum value for normalization.
    vmax : float
        Maximum value for normalization.
    
    Returns
    -------
    np.ndarray
        Normalized frame in the range [vmin, vmax].
    """
    frame_float = frame.astype(np.float32)
    
    # Get min and max intensities in this frame
    f_min = frame_float.min()
    f_max = frame_float.max()
    
    # Avoid division by zero
    if f_max - f_min < 1e-6:
        return np.full_like(frame_float, (vmin + vmax) / 2.0)
    
    # Normalize to [0, 1] then scale to [vmin, vmax]
    normalized = (frame_float - f_min) / (f_max - f_min)
    scaled = normalized * (vmax - vmin) + vmin
    
    return scaled


def segment_domains(frame: np.ndarray, threshold_method: str = 'otsu', blur_kernel: int = 5) -> tuple:
    """
    Segment frame into domains based on intensity thresholding.
    
    Parameters
    ----------
    frame : np.ndarray
        Input grayscale frame (0-255).
    threshold_method : str
        Method for thresholding: 'otsu', 'mean', or 'median'.
    blur_kernel : int
        Gaussian blur kernel size for noise reduction (odd number).
    
    Returns
    -------
    mask : np.ndarray (bool)
        Binary mask where True = high intensity domain, False = low intensity domain.
    threshold_value : float
        The threshold value used for segmentation.
    """
    # Apply Gaussian blur to reduce noise
    if blur_kernel > 1:
        blurred = cv2.GaussianBlur(frame, (blur_kernel, blur_kernel), 0)
    else:
        blurred = frame
    
    # Determine threshold
    if threshold_method == 'otsu':
        threshold_value, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = mask > 0
    elif threshold_method == 'mean':
        threshold_value = blurred.mean()
        mask = blurred > threshold_value
    elif threshold_method == 'median':
        threshold_value = np.median(blurred)
        mask = blurred > threshold_value
    else:
        raise ValueError(f"Unknown threshold method: {threshold_method}")
    
    return mask, threshold_value


def extract_needle_domains(
    domain_mask: np.ndarray,
    gray_frame: np.ndarray,
    *,
    min_area: int = 50,
    max_area: int | None = 5000,
    min_aspect_ratio: float = 3.0,
    min_length_px: int | None = 100,
    growth_radius_px: int = 3,
    growth_iterations: int = 1,
    intensity_tolerance: float = 15.0,
) -> np.ndarray:
    """Filter and grow high-intensity regions to keep only needle domains.

    Parameters
    ----------
    domain_mask : np.ndarray
        Boolean mask produced by thresholding.
    gray_frame : np.ndarray
        Grayscale ROI used to compare intensities while growing a region.
    min_area : int
        Smallest connected-component area to keep (in pixels).
    max_area : int | None
        Largest connected-component area to keep. Set None to disable.
    min_aspect_ratio : float
        Minimum width/height (or vice-versa) ratio to consider a component needle-like.
    min_length_px : int | None
        Minimum bounding-box length (pixels) for a domain to qualify. None disables check.
    growth_radius_px : int
        Radius (pixels) for the structuring element used to probe nearby pixels.
    growth_iterations : int
        Number of dilation steps when expanding the candidate region.
    intensity_tolerance : float
        Maximum absolute intensity difference allowed when including nearby pixels.

    Returns
    -------
    np.ndarray
        Boolean mask containing only components that satisfy the shape constraints.
    """

    if domain_mask.dtype != np.uint8:
        binary = (domain_mask > 0).astype(np.uint8)
    else:
        binary = domain_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    needle_mask = np.zeros_like(domain_mask, dtype=bool)

    kernel_size = max(3, 2 * int(max(1, growth_radius_px)) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    gray_int = gray_frame.astype(np.int16)

    for label_id in range(1, num_labels):  # Skip background label 0
        area = stats[label_id, cv2.CC_STAT_AREA]
        width = stats[label_id, cv2.CC_STAT_WIDTH]
        height = stats[label_id, cv2.CC_STAT_HEIGHT]

        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        shorter = max(1, min(width, height))  # Prevent divide-by-zero
        longer = max(width, height)
        aspect_ratio = longer / shorter

        if min_length_px is not None and longer < min_length_px:
            continue

        if aspect_ratio < min_aspect_ratio:
            continue

        component_mask = labels == label_id
        component_intensity = gray_int[component_mask]
        if component_intensity.size == 0:
            continue

        mean_intensity = float(component_intensity.mean())
        expanded = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=growth_iterations).astype(bool)
        similar = np.abs(gray_int - mean_intensity) <= intensity_tolerance
        grown_component = (expanded | component_mask) & similar

        needle_mask |= grown_component

    return needle_mask


def process_video_frames(
    video_path: str,
    roi: tuple[int, int, int, int] = None,
    output_dir: str = None,
    output_video_path: str = None,
    output_gif_path: str = None,
    threshold_method: str = 'otsu',
    blur_kernel: int = 5,
    save_frames: bool = True,
    display_frames: bool = False,
    frame_step: int = 1,
    invert_domains: bool = False,
    needle_params: dict | None = None,
    max_frames: int | None = None,
):
    """
    Process video frame by frame: segment domains and create binary -1/+1 representation.
    
    Parameters
    ----------
    video_path : str
        Path to input video file.
    roi : tuple[int, int, int, int]
        ROI coordinates (x1, y1, x2, y2). If None, uses full frame.
    output_dir : str
        Directory to save processed frames. If None, creates 'domain_output' folder.
    output_video_path : str
        Path for output video file. If None, no video is created.
    output_gif_path : str
        Path for output GIF file. If None, no GIF is created.
    threshold_method : str
        Thresholding method: 'otsu', 'mean', or 'median'.
    blur_kernel : int
        Gaussian blur kernel size (odd number).
    save_frames : bool
        Whether to save processed frames to disk.
    display_frames : bool
        Whether to display frames during processing (slows down processing).
    frame_step : int
        Process every Nth frame (1 = all frames).
    invert_domains : bool
        If True, inverts the domain mapping (high intensity = -1, low = +1).
    needle_params : dict | None
        Dictionary that configures the needle extraction stage. Supported keys:
        'min_area', 'max_area', 'min_aspect_ratio', 'min_length_px',
        'growth_radius_px', 'growth_iterations', 'intensity_tolerance'.
    max_frames : int | None
        When set, stops after processing this many frames (useful for debugging).
    
    Returns
    -------
    results : dict
        Dictionary containing:
        - 'frame_indices': list of processed frame indices
        - 'threshold_values': list of threshold values used
        - 'needle_ratios': list of needle-domain area ratios
        - 'binary_frames': list of binary domain frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    # Create output directory
    if output_dir is None:
        output_dir = "domain_output"
    if save_frames:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving processed frames to: {output_dir}")
    
    if needle_params is None:
        needle_params = {
            "min_area": 40,
            "max_area": 4000,
            "min_aspect_ratio": 5.0,
            "min_length_px": 90,
            "growth_radius_px": 1,
            "growth_iterations": 1,
            "intensity_tolerance": 10.0,
        }

    min_area = needle_params.get("min_area", 50)
    max_area = needle_params.get("max_area", 5000)
    min_aspect_ratio = needle_params.get("min_aspect_ratio", 3.0)
    min_length_px = needle_params.get("min_length_px", 100)
    growth_radius_px = needle_params.get("growth_radius_px", 3)
    growth_iterations = needle_params.get("growth_iterations", 1)
    intensity_tolerance = needle_params.get("intensity_tolerance", 15.0)

    frame_indices = []
    threshold_values = []
    needle_ratios = []
    binary_frames = []
    visualization_frames = []
    
    frame_idx = 0
    processed_count = 0
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # Default fallback
    
    print(f"Total frames in video: {total_frames}")
    print(f"FPS: {fps}")
    if roi is not None:
        print(f"ROI: {roi}")
    print(f"Processing every {frame_step} frame(s)...")
    if max_frames is not None:
        print(f"Debug mode: limiting to first {max_frames} processed frame(s).")
    
    # Video writer setup
    video_writer = None
    first_frame_shape = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames if frame_step > 1
        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue
        
        # Convert to grayscale
        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Apply ROI if specified
        if roi is not None:
            x1, y1, x2, y2 = roi
            h, w = gray.shape[:2]
            x1_c = max(0, min(w, x1))
            x2_c = max(0, min(w, x2))
            y1_c = max(0, min(h, y1))
            y2_c = max(0, min(h, y2))
            gray_roi = gray[y1_c:y2_c, x1_c:x2_c]
        else:
            gray_roi = gray
        
        # Segment domains
        domain_mask, threshold_val = segment_domains(
            gray_roi, 
            threshold_method=threshold_method, 
            blur_kernel=blur_kernel
        )
        
        # Keep only elongated, needle-like domains
        needle_mask = extract_needle_domains(
            domain_mask.astype(np.uint8),
            gray_roi,
            min_area=min_area,
            max_area=max_area,
            min_aspect_ratio=min_aspect_ratio,
            min_length_px=min_length_px,
            growth_radius_px=growth_radius_px,
            growth_iterations=growth_iterations,
            intensity_tolerance=intensity_tolerance,
        )

        # Create binary representation: +1 for needle domain, -1 for background
        if invert_domains:
            binary_frame = np.where(needle_mask, -1.0, 1.0).astype(np.float32)
        else:
            binary_frame = np.where(needle_mask, 1.0, -1.0).astype(np.float32)
        
        # Calculate needle ratio (fraction of ROI covered by needles)
        needle_ratio = needle_mask.sum() / needle_mask.size if needle_mask.size else 0.0
        
        # Store results
        frame_indices.append(frame_idx)
        threshold_values.append(threshold_val)
        needle_ratios.append(needle_ratio)
        binary_frames.append(binary_frame)
        
        # Create visualization
        if save_frames or display_frames or output_video_path or output_gif_path:
            # Create figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original frame (ROI)
            axes[0].imshow(gray_roi, cmap='gray', vmin=0, vmax=255)
            axes[0].set_title(f'Original Frame {frame_idx}' + (' (ROI)' if roi else ''))
            axes[0].axis('off')
            
            # Needle-only mask
            axes[1].imshow(needle_mask, cmap='Blues', vmin=0, vmax=1)
            axes[1].set_title(
                'Needle Domains' +
                f"\n(Threshold: {threshold_val:.1f}, Coverage: {needle_ratio:.2%})"
            )
            axes[1].axis('off')
            
            # Binary representation -1 to +1
            norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
            im = axes[2].imshow(binary_frame, cmap='RdBu_r', norm=norm)
            axes[2].set_title('Binary Domain [-1, +1]')
            axes[2].axis('off')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
            
            fig.tight_layout()
            
            if save_frames:
                output_path = os.path.join(output_dir, f"frame_{frame_idx:05d}.png")
                plt.savefig(output_path, dpi=100, bbox_inches='tight')
            
            # Save figure to buffer for video/gif creation
            if output_video_path or output_gif_path:
                fig.canvas.draw()
                # Get the RGBA buffer and convert to RGB
                buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                w, h = fig.canvas.get_width_height()
                
                # Handle HiDPI displays (Retina) where buffer is larger than logical size
                if buf.size != w * h * 4:
                    scale = int(np.sqrt(buf.size / (w * h * 4)))
                    w *= scale
                    h *= scale
                
                img_array = buf.reshape((h, w, 4))[:, :, :3]  # Remove alpha channel
                visualization_frames.append(img_array)
                
                # Initialize video writer with first frame dimensions
                if video_writer is None and output_video_path:
                    first_frame_shape = img_array.shape
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_writer = cv2.VideoWriter(
                        output_video_path,
                        fourcc,
                        fps / frame_step,
                        (first_frame_shape[1], first_frame_shape[0])
                    )
                
                # Write frame to video
                if video_writer is not None:
                    # Convert RGB to BGR for cv2
                    bgr_frame = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    video_writer.write(bgr_frame)
            
            if display_frames:
                plt.show()
            else:
                plt.close(fig)
        
        processed_count += 1
        if processed_count % 10 == 0:
            print(f"Processed {processed_count} frames (frame {frame_idx}/{total_frames})...")
        
        frame_idx += 1

        if max_frames is not None and processed_count >= max_frames:
            print(f"Reached debug frame limit ({max_frames}). Stopping early.")
            break
    
    cap.release()
    
    # Finalize video writer
    if video_writer is not None:
        video_writer.release()
        print(f"Video saved to: {output_video_path}")
    
    # Create GIF if requested
    if output_gif_path and len(visualization_frames) > 0:
        print(f"Creating GIF with {len(visualization_frames)} frames...")
        pil_frames = [Image.fromarray(frame) for frame in visualization_frames]
        pil_frames[0].save(
            output_gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / (fps / frame_step)),  # milliseconds per frame
            loop=0
        )
        print(f"GIF saved to: {output_gif_path}")
    
    print(f"\nProcessing complete! Processed {processed_count} frames.")
    
    results = {
        'frame_indices': frame_indices,
        'threshold_values': threshold_values,
        'needle_ratios': needle_ratios,
        'binary_frames': binary_frames,
    }
    
    return results


def plot_analysis(results: dict, video_path: str):
    """
    Plot analysis of domain evolution over time.
    
    Parameters
    ----------
    results : dict
        Results dictionary from process_video_frames.
    video_path : str
        Path to video file (for title).
    """
    frame_indices = np.array(results['frame_indices'])
    threshold_values = np.array(results['threshold_values'])
    needle_ratios = np.array(results['needle_ratios'])
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Plot threshold values over time
    axes[0].plot(frame_indices, threshold_values, 'b-', linewidth=1.5)
    axes[0].set_ylabel('Threshold Value', fontsize=12)
    axes[0].set_title(f'Domain Analysis: {os.path.basename(video_path)}', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # Plot needle coverage over time
    axes[1].plot(frame_indices, needle_ratios * 100, 'r-', linewidth=1.5)
    axes[1].set_xlabel('Frame Index', fontsize=12)
    axes[1].set_ylabel('Needle Coverage (%)', fontsize=12)
    axes[1].set_ylim([0, 100])
    axes[1].grid(True, alpha=0.3)
    
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Configuration
    video_path = "stabilized11s_grayscale_megacropped.mov"  # Change to your video file
    output_dir = "domain_output"
    output_video_path = "domain_output/domain_analysis.mp4"  # Set to None to skip video
    output_gif_path = "domain_output/domain_analysis.gif"  # Set to None to skip GIF
    
    # Step 1: Select ROI
    print("Step 1: Select ROI from video...")
    roi = select_roi_from_video(video_path)
    if roi is None:
        print("ROI selection cancelled. Exiting.")
        exit()
    
    print(f"Selected ROI: {roi}")
    print("-" * 60)
    
    # Processing parameters
    threshold_method = 'otsu'  # Options: 'otsu', 'mean', 'median'
    blur_kernel = 5  # Gaussian blur kernel size (odd number, use 1 for no blur)
    frame_step = 1  # Process every Nth frame (1 = all frames, 5 = every 5th frame for faster processing)
    invert_domains = False  # Set to True if needle domains are dark instead of bright
    needle_params = {
        "min_area": 40,          # pixels
        "max_area": 4000,        # pixels
        "min_aspect_ratio": 5.0, # very elongated needles
        "min_length_px": 90,     # require thinner streaks
        "growth_radius_px": 1,   # minimal dilation to keep thin lines
        "growth_iterations": 1,  # single pass
        "intensity_tolerance": 100.0,  # stricter similarity
    }
    debug_max_frames = None  # Set to None to process full video
    
    # Output options
    save_frames = False  # Save individual processed frames as images (can be slow)
    display_frames = False  # Display frames during processing (very slow!)
    
    print(f"\nStep 2: Processing video: {video_path}")
    print(f"Threshold method: {threshold_method}")
    print(f"Blur kernel size: {blur_kernel}")
    print(f"Frame step: {frame_step}")
    print(f"Invert domains: {invert_domains}")
    print(f"Needle filters: {needle_params}")
    print(f"Debug max frames: {debug_max_frames}")
    print("-" * 60)
    
    # Process video
    results = process_video_frames(
        video_path=video_path,
        roi=roi,
        output_dir=output_dir,
        output_video_path=output_video_path,
        output_gif_path=output_gif_path,
        threshold_method=threshold_method,
        blur_kernel=blur_kernel,
        save_frames=save_frames,
        display_frames=display_frames,
        frame_step=frame_step,
        invert_domains=invert_domains,
        needle_params=needle_params,
        max_frames=debug_max_frames,
    )
    
    # Plot analysis
    print("\nStep 3: Generating analysis plots...")
    plot_analysis(results, video_path)
    
    print("\nDone!")
