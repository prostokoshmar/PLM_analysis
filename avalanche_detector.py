#!/usr/bin/env python3
"""
Avalanche Event Detector for PLM Videos

Detects discrete Barkhausen-like avalanche events using frame-difference energy
and robust MAD-based thresholding.

Usage:
    1. Edit PARAMETERS section below
    2. Run: python avalanche_detector.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
from datetime import datetime

# =============================================================================
# PARAMETERS - EDIT THESE VALUES
# =============================================================================

# Input video file
VIDEO_PATH = "output/LAO_enhanced_domains.mov"

# Output directory
OUTPUT_DIR = "output/avalanches"

# ROIs to analyze (None = analyze full frame)
# Format: list of (x1, y1, x2, y2) tuples
# Example: [(100, 100, 300, 300), (400, 100, 600, 300)]
ROIS = None

# Threshold multiplier for MAD-based detection
# threshold = median + K * MAD
# Higher K = fewer, more significant events
K_THRESHOLD = 4.0

# K sweep - detect events for multiple K values
K_LIST = [3.0, 4.0, 5.0, 6.0]

# Minimum event duration (frames)
MIN_EVENT_DURATION = 2

# High-pass filter to remove slow trends (drift, focus, illumination)
HP_WINDOW_S = 0.5  # Window size in seconds (0.3-1.0 typical)
HP_CLIP_NEG = True  # Clip negative values after high-pass

# Local MAD window (instead of global threshold)
USE_LOCAL_MAD = True
MAD_WINDOW_S = 1.0  # Window size in seconds for local MAD

# Frame normalization
NORMALIZE_BY_FRAME_MEAN = True  # Normalize by mean brightness

# ROI aggregation mode
ROI_MODE = "max"  # "max" or "mean" - max captures local avalanches better

# Voltage parameters
V_MAX = 70.0  # Maximum voltage - will create 0 -> V_max -> 0 triangular ramp

# Spatial locality visualization
N_SPATIAL_EVENTS = 2  # Number of strongest events to visualize

# CV(t) = STD/Mean parameters
CV_AGG = "max"  # "max" or "mean" for ROI aggregation
EPS = 1e-6  # Small constant to avoid division by zero

# =============================================================================
# VOLTAGE MAPPING
# =============================================================================

def voltage_from_map(times, voltage_map):
    """
    Get voltage at each time point using linear interpolation.
    
    Parameters
    ----------
    times : np.ndarray
        Time values in seconds
    voltage_map : list of tuples
        List of (time_s, voltage_V) points for piecewise-linear interpolation
    
    Returns
    -------
    voltages : np.ndarray
        Voltage at each time point
    """
    if not voltage_map or len(voltage_map) < 2:
        return np.zeros_like(times)
    
    map_times = np.array([t for t, v in voltage_map])
    map_voltages = np.array([v for t, v in voltage_map])
    
    # Linear interpolation
    voltages = np.interp(times, map_times, map_voltages)
    
    return voltages


# =============================================================================
# FRAME DIFFERENCE ENERGY COMPUTATION
# =============================================================================

def compute_frame_difference_energy_and_cv(video_path, rois=None):
    """
    Compute frame-difference energy E(t) and CV(t) = STD/Mean in single pass.
    
    Parameters
    ----------
    video_path : str
        Path to video file
    rois : list of tuples, optional
        List of ROIs as (x1, y1, x2, y2). If None, use full frame.
    
    Returns
    -------
    energy : np.ndarray
        Energy trace (length = n_frames - 1)
    cv : np.ndarray
        CV trace (length = n_frames - 1)
    fps : float
        Frames per second
    times : np.ndarray
        Time values in seconds
    """
    print(f"\n{'='*60}")
    print(f"Computing frame-difference energy and CV")
    print(f"{'='*60}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {video_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    
    if rois is None:
        print(f"  Analyzing: Full frame")
    else:
        print(f"  Analyzing: {len(rois)} ROIs")
    
    # Read first frame
    ret, prev_frame = cap.read()
    if not ret:
        raise IOError("Cannot read first frame")
    
    # Convert to grayscale float
    if prev_frame.ndim == 3:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        prev_gray = prev_frame.astype(np.float32)
    
    energy = []
    cv_trace = []
    frame_idx = 1
    
    while True:
        ret, curr_frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale float
        if curr_frame.ndim == 3:
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            curr_gray = curr_frame.astype(np.float32)
        
        # Compute frame difference
        diff = np.abs(curr_gray - prev_gray)
        
        # Compute CV for current frame
        if rois is not None:
            # Aggregate energy and CV across all ROIs
            roi_energies = []
            roi_cvs = []
            for (x1, y1, x2, y2) in rois:
                roi_diff = diff[y1:y2, x1:x2]
                roi_curr = curr_gray[y1:y2, x1:x2]
                
                roi_energies.append(np.mean(roi_diff))
                roi_mean = np.mean(roi_curr)
                roi_std = np.std(roi_curr)
                roi_cvs.append(roi_std / (roi_mean + EPS))
            
            # Use max or mean depending on mode
            if ROI_MODE == "max":
                frame_energy = np.max(roi_energies)
            else:
                frame_energy = np.mean(roi_energies)
            
            if CV_AGG == "max":
                frame_cv = np.max(roi_cvs)
            else:
                frame_cv = np.mean(roi_cvs)
        else:
            # Full frame
            frame_energy = np.mean(diff)
            frame_mean = np.mean(curr_gray)
            frame_std = np.std(curr_gray)
            frame_cv = frame_std / (frame_mean + EPS)
        
        # Normalize energy by frame mean brightness (optional)
        if NORMALIZE_BY_FRAME_MEAN:
            frame_mean_brightness = np.mean(curr_gray)
            frame_energy = frame_energy / (frame_mean_brightness + EPS)
        
        energy.append(frame_energy)
        cv_trace.append(frame_cv)
        prev_gray = curr_gray
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames...", end='\r')
    
    print(f"  Processed {frame_idx}/{total_frames} frames... Done!")
    
    cap.release()
    
    energy = np.array(energy)
    cv_trace = np.array(cv_trace)
    times = np.arange(len(energy)) / fps
    
    print(f"  Energy trace length: {len(energy)} samples")
    print(f"  CV trace length: {len(cv_trace)} samples")
    print(f"  Duration: {times[-1]:.2f} seconds")
    
    return energy, cv_trace, fps, times


# =============================================================================
# HIGH-PASS FILTER
# =============================================================================

def apply_highpass_filter(energy, fps, window_s=0.5, clip_negative=True):
    """
    Apply high-pass filter to remove slow trends (drift, focus changes, illumination).
    
    Parameters
    ----------
    energy : np.ndarray
        Energy trace
    fps : float
        Frames per second
    window_s : float
        Window size in seconds for moving average
    clip_negative : bool
        Clip negative values to zero
    
    Returns
    -------
    energy_hp : np.ndarray
        High-pass filtered energy
    trend : np.ndarray
        Removed trend (for visualization)
    """
    win = max(3, int(round(window_s * fps)))
    kernel = np.ones(win) / win
    trend = np.convolve(energy, kernel, mode='same')
    energy_hp = energy - trend
    
    if clip_negative:
        energy_hp = np.clip(energy_hp, 0, None)
    
    return energy_hp, trend


# =============================================================================
# MAD-BASED EVENT DETECTION
# =============================================================================

def compute_mad(data):
    """Compute Median Absolute Deviation (MAD)."""
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    return mad


def detect_avalanche_events(energy, times, fps, voltages, K=6.0, min_duration=1, 
                          use_local_mad=False, mad_window_s=1.0):
    """
    Detect avalanche events using MAD-based threshold.
    
    Parameters
    ----------
    energy : np.ndarray
        Energy trace (preferably high-pass filtered)
    times : np.ndarray
        Time values
    fps : float
        Frames per second
    voltages : np.ndarray
        Voltage at each time point
    K : float
        Threshold multiplier (threshold = median + K * MAD)
    min_duration : int
        Minimum event duration in frames
    use_local_mad : bool
        Use local (rolling) MAD instead of global
    mad_window_s : float
        Window size in seconds for local MAD
    
    Returns
    -------
    events : list of dict
        Each event contains:
        - start_idx, end_idx: frame indices
        - start_time, end_time: time in seconds
        - duration: duration in seconds
        - peak_energy: maximum energy in event
        - peak_energy_idx: index of peak energy within event
        - integrated_energy: sum of energy in event
        - V_start, V_peak, V_end: voltages at event boundaries and peak
    threshold : np.ndarray or float
        Detection threshold used (array if local, scalar if global)
    """
    print(f"\n{'='*60}")
    print(f"Detecting avalanche events (K={K})")
    print(f"{'='*60}")
    
    if use_local_mad:
        # Local MAD threshold
        print(f"Using LOCAL MAD (window={mad_window_s}s)")
        w = max(10, int(round(mad_window_s * fps)))
        threshold = np.zeros_like(energy)
        
        for i in range(len(energy)):
            a = max(0, i - w//2)
            b = min(len(energy), i + w//2)
            med = np.median(energy[a:b])
            mad = np.median(np.abs(energy[a:b] - med)) + 1e-12
            threshold[i] = med + K * mad
        
        print(f"  Threshold range: [{np.min(threshold):.4f}, {np.max(threshold):.4f}]")
        print(f"  Mean threshold: {np.mean(threshold):.4f}")
        
        # Find frames above threshold
        above_threshold = energy > threshold
    else:
        # Global MAD threshold
        print(f"Using GLOBAL MAD")
        median = np.median(energy)
        mad = compute_mad(energy)
        threshold = median + K * mad
        
        print(f"Energy statistics:")
        print(f"  Median: {median:.4f}")
        print(f"  MAD: {mad:.4f}")
        print(f"  Threshold (median + {K}*MAD): {threshold:.4f}")
        
        # Find frames above threshold
        above_threshold = energy > threshold
    
    # Merge consecutive frames into events
    events = []
    in_event = False
    event_start = None
    
    for i in range(len(above_threshold)):
        if above_threshold[i] and not in_event:
            # Event starts
            in_event = True
            event_start = i
        elif not above_threshold[i] and in_event:
            # Event ends
            in_event = False
            event_end = i - 1
            
            # Check minimum duration
            if event_end - event_start + 1 >= min_duration:
                event_energy = energy[event_start:event_end+1]
                peak_idx_rel = np.argmax(event_energy)
                peak_idx = event_start + peak_idx_rel
                
                events.append({
                    'start_idx': event_start,
                    'end_idx': event_end,
                    'start_time': times[event_start],
                    'end_time': times[event_end],
                    'duration': times[event_end] - times[event_start],
                    'peak_energy': np.max(event_energy),
                    'peak_energy_idx': peak_idx,
                    'integrated_energy': np.sum(event_energy),
                    'frames': event_end - event_start + 1,
                    'V_start': voltages[event_start],
                    'V_peak': voltages[peak_idx],
                    'V_end': voltages[event_end]
                })
    
    # Handle event that extends to end of trace
    if in_event:
        event_end = len(above_threshold) - 1
        if event_end - event_start + 1 >= min_duration:
            event_energy = energy[event_start:event_end+1]
            peak_idx_rel = np.argmax(event_energy)
            peak_idx = event_start + peak_idx_rel
            
            events.append({
                'start_idx': event_start,
                'end_idx': event_end,
                'start_time': times[event_start],
                'end_time': times[event_end],
                'duration': times[event_end] - times[event_start],
                'peak_energy': np.max(event_energy),
                'peak_energy_idx': peak_idx,
                'integrated_energy': np.sum(event_energy),
                'frames': event_end - event_start + 1,
                'V_start': voltages[event_start],
                'V_peak': voltages[peak_idx],
                'V_end': voltages[event_end]
            })
    
    print(f"\nDetected {len(events)} avalanche events")
    print(f"  Min duration: {min_duration} frames")
    
    return events, threshold


# =============================================================================
# EVENT STATISTICS
# =============================================================================

def analyze_events(events, times, n_cycles=1):
    """
    Analyze event statistics.
    
    Parameters
    ----------
    events : list of dict
        Detected events
    times : np.ndarray
        Time array
    n_cycles : int
        Number of voltage cycles
    
    Returns
    -------
    stats : dict
        Event statistics
    """
    if len(events) == 0:
        print("\nNo events detected!")
        return None
    
    print(f"\n{'='*60}")
    print(f"EVENT STATISTICS")
    print(f"{'='*60}")
    
    durations = [e['duration'] for e in events]
    peak_energies = [e['peak_energy'] for e in events]
    integrated_energies = [e['integrated_energy'] for e in events]
    frames_per_event = [e['frames'] for e in events]
    
    total_duration = times[-1]
    events_per_cycle = len(events) / n_cycles
    
    stats = {
        'n_events': len(events),
        'n_cycles': n_cycles,
        'events_per_cycle': events_per_cycle,
        'total_duration': total_duration,
        'durations': durations,
        'median_duration': np.median(durations),
        'mean_duration': np.mean(durations),
        'std_duration': np.std(durations),
        'peak_energies': peak_energies,
        'median_peak_energy': np.median(peak_energies),
        'mean_peak_energy': np.mean(peak_energies),
        'integrated_energies': integrated_energies,
        'median_integrated_energy': np.median(integrated_energies),
        'mean_integrated_energy': np.mean(integrated_energies),
        'frames_per_event': frames_per_event,
        'median_frames': np.median(frames_per_event),
        'mean_frames': np.mean(frames_per_event)
    }
    
    print(f"Total events: {stats['n_events']}")
    print(f"Events per cycle: {stats['events_per_cycle']:.1f}")
    print(f"\nEvent duration:")
    print(f"  Median: {stats['median_duration']:.4f} s ({stats['median_frames']:.1f} frames)")
    print(f"  Mean: {stats['mean_duration']:.4f} s ± {stats['std_duration']:.4f} s")
    print(f"  Range: [{min(durations):.4f}, {max(durations):.4f}] s")
    print(f"\nPeak energy:")
    print(f"  Median: {stats['median_peak_energy']:.4f}")
    print(f"  Mean: {stats['mean_peak_energy']:.4f}")
    print(f"  Range: [{min(peak_energies):.4f}, {max(peak_energies):.4f}]")
    print(f"\nIntegrated energy:")
    print(f"  Median: {stats['median_integrated_energy']:.4f}")
    print(f"  Mean: {stats['mean_integrated_energy']:.4f}")
    print(f"  Range: [{min(integrated_energies):.4f}, {max(integrated_energies):.4f}]")
    
    return stats


# =============================================================================
# SPATIAL LOCALITY VISUALIZATION
# =============================================================================

def plot_spatial_locality_for_event(video_path, event, event_num, output_dir):
    """
    Create spatial locality figure for a single event.
    Shows frames at peak and difference.
    """
    peak_idx = event['peak_energy_idx']
    
    # Open video and seek to peak frame
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Warning: Cannot open video for spatial plot")
        return
    
    # Read frame at peak
    cap.set(cv2.CAP_PROP_POS_FRAMES, peak_idx)
    ret1, frame1 = cap.read()
    
    # Read next frame
    ret2, frame2 = cap.read()
    cap.release()
    
    if not ret1 or not ret2:
        print(f"  Warning: Cannot read frames for event {event_num}")
        return
    
    # Convert to grayscale
    if frame1.ndim == 3:
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = frame1
        gray2 = frame2
    
    # Compute difference
    diff = np.abs(gray2.astype(np.float32) - gray1.astype(np.float32))
    
    # Compute statistics
    mean1 = np.mean(gray1)
    mean2 = np.mean(gray2)
    mean_diff = np.mean(diff)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Frame 1
    axes[0].imshow(gray1, cmap='gray')
    axes[0].set_title(f'Frame at t={event["start_time"]:.3f}s, V={event["V_peak"]:.1f}V\n' +
                     f'Mean intensity: {mean1:.1f}', fontsize=10)
    axes[0].axis('off')
    
    # Frame 2
    axes[1].imshow(gray2, cmap='gray')
    axes[1].set_title(f'Frame at t={event["start_time"]+1/30:.3f}s (next frame)\n' +
                     f'Mean intensity: {mean2:.1f}', fontsize=10)
    axes[1].axis('off')
    
    # Difference
    im = axes[2].imshow(diff, cmap='hot')
    axes[2].set_title(f'|ΔI| (absolute difference)\n' +
                     f'Mean |ΔI|: {mean_diff:.2f}', fontsize=10)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    
    fig.suptitle(f'Event #{event_num}: Spatial Locality (Integrated Energy={event["integrated_energy"]:.2f})', 
                fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    # Save
    output_path = os.path.join(output_dir, f"spatial_event_{event_num:02d}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()


def create_spatial_locality_plots(video_path, events, output_dir, n_events=2):
    """
    Create spatial locality plots for top N events by integrated energy.
    """
    if len(events) == 0:
        return
    
    print(f"\n{'='*60}")
    print(f"Creating spatial locality plots for top {n_events} events")
    print(f"{'='*60}")
    
    # Sort by integrated energy and pick top N
    sorted_events = sorted(events, key=lambda e: e['integrated_energy'], reverse=True)
    top_events = sorted_events[:min(n_events, len(sorted_events))]
    
    for i, event in enumerate(top_events, 1):
        plot_spatial_locality_for_event(video_path, event, i, output_dir)


# =============================================================================
# CV COINCIDENCE PLOT
# =============================================================================

def plot_cv_coincidence(times, voltages, cv_trace, events, output_dir):
    """
    Plot CV(t) with detected event markers.
    """
    print(f"\n{'='*60}")
    print(f"Creating CV coincidence plot")
    print(f"{'='*60}")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                     gridspec_kw={'height_ratios': [1, 3]})
    
    # Top: Voltage
    ax1.plot(times, voltages, 'b-', linewidth=1.5, label='Applied Voltage')
    ax1.set_ylabel('Voltage (V)', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    ax1.set_title('CV(t) = STD/Mean Coincidence with Avalanche Events', 
                 fontsize=13, fontweight='bold')
    
    # Bottom: CV trace
    ax2.plot(times, cv_trace, 'purple', linewidth=1.0, alpha=0.7, label='CV(t) = STD/Mean')
    
    # Mark event peak times with vertical lines
    for event in events:
        peak_time = times[event['peak_energy_idx']]
        peak_voltage = event['V_peak']
        ax2.axvline(peak_time, color='orange', linestyle='--', linewidth=0.8, alpha=0.6)
    
    # Add single legend entry for event lines
    if len(events) > 0:
        ax2.axvline(-1, color='orange', linestyle='--', linewidth=0.8, 
                   label=f'Event peaks (N={len(events)})')
    
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('CV = STD/Mean', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_xlim(times[0], times[-1])
    
    fig.tight_layout()
    
    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"cv_coincidence_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    
    plt.close()


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_energy_trace_with_events(times, energy, energy_hp, events, threshold, voltage, output_dir, K=None):
    """
    Plot energy trace with detected events and voltage overlay.
    """
    print(f"\n{'='*60}")
    print(f"Creating plots")
    print(f"{'='*60}")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, 
                                     gridspec_kw={'height_ratios': [1, 3]})
    
    # Top: Voltage
    ax1.plot(times, voltage, 'b-', linewidth=1.5, label='Applied Voltage')
    ax1.set_ylabel('Voltage (V)', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    title = f'Avalanche Event Detection (K={K})' if K else 'Avalanche Event Detection'
    ax1.set_title(title, fontsize=13, fontweight='bold')
    
    # Bottom: Energy trace
    # Show raw energy (gray) and high-pass (black)
    if energy_hp is not None and not np.array_equal(energy, energy_hp):
        ax2.plot(times, energy, 'gray', linewidth=0.8, alpha=0.4, label='Raw energy')
        ax2.plot(times, energy_hp, 'k-', linewidth=0.8, alpha=0.8, label='High-pass energy')
    else:
        ax2.plot(times, energy, 'k-', linewidth=0.8, alpha=0.6, label='Frame-difference energy')
    
    # Plot threshold (handle both scalar and array)
    if isinstance(threshold, (int, float)):
        ax2.axhline(threshold, color='r', linestyle='--', linewidth=1.5, label='Threshold')
    else:
        ax2.plot(times, threshold, 'r--', linewidth=1.5, label='Threshold (local MAD)')
    
    # Highlight events
    for event in events:
        ax2.axvspan(event['start_time'], event['end_time'], 
                   alpha=0.3, color='orange', edgecolor='none')
    
    # Add legend entry for events
    if len(events) > 0:
        ax2.axvspan(-1, -0.9, alpha=0.3, color='orange', 
                   edgecolor='none', label=f'Detected events (N={len(events)})')
    
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Energy (mean |ΔI|)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_xlim(times[0], times[-1])
    
    fig.tight_layout()
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"avalanche_trace_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    
    plt.show()


def plot_event_histograms(stats, output_dir):
    """
    Plot histograms of event properties.
    """
    if stats is None or stats['n_events'] == 0:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Duration histogram
    ax = axes[0, 0]
    ax.hist(stats['durations'], bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(stats['median_duration'], color='r', linestyle='--', 
              linewidth=2, label=f'Median: {stats["median_duration"]:.4f} s')
    ax.set_xlabel('Duration (s)', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Event Duration Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Frames per event histogram
    ax = axes[0, 1]
    ax.hist(stats['frames_per_event'], bins=20, color='seagreen', alpha=0.7, edgecolor='black')
    ax.axvline(stats['median_frames'], color='r', linestyle='--', 
              linewidth=2, label=f'Median: {stats["median_frames"]:.1f} frames')
    ax.set_xlabel('Frames per event', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Event Duration (frames)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Peak energy histogram
    ax = axes[1, 0]
    ax.hist(stats['peak_energies'], bins=20, color='coral', alpha=0.7, edgecolor='black')
    ax.axvline(stats['median_peak_energy'], color='r', linestyle='--', 
              linewidth=2, label=f'Median: {stats["median_peak_energy"]:.4f}')
    ax.set_xlabel('Peak Energy', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Peak Energy Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Integrated energy histogram (log scale)
    ax = axes[1, 1]
    ax.hist(stats['integrated_energies'], bins=20, color='mediumpurple', alpha=0.7, edgecolor='black')
    ax.axvline(stats['median_integrated_energy'], color='r', linestyle='--', 
              linewidth=2, label=f'Median: {stats["median_integrated_energy"]:.4f}')
    ax.set_xlabel('Integrated Energy', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Integrated Energy Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    fig.tight_layout()
    
    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"avalanche_histograms_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    
    plt.show()


def save_event_list(events, stats, output_dir):
    """
    Save detailed event list to text file.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"avalanche_events_{timestamp}.txt")
    
    with open(output_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("AVALANCHE EVENT LIST\n")
        f.write("="*60 + "\n\n")
        
        if stats:
            f.write(f"Total events: {stats['n_events']}\n")
            f.write(f"Events per cycle: {stats['events_per_cycle']:.1f}\n")
            f.write(f"Median duration: {stats['median_duration']:.4f} s\n")
            f.write(f"Median peak energy: {stats['median_peak_energy']:.4f}\n")
            f.write(f"Median integrated energy: {stats['median_integrated_energy']:.4f}\n")
            f.write("\n")
        
        f.write("-"*60 + "\n")
        f.write(f"{'#':>5} {'Start(s)':>10} {'End(s)':>10} {'Dur(s)':>10} "
                f"{'Frames':>8} {'V_start':>8} {'V_peak':>8} {'V_end':>8} {'Peak':>12} {'Integrated':>12}\n")
        f.write("-"*60 + "\n")
        
        for i, event in enumerate(events, 1):
            f.write(f"{i:5d} {event['start_time']:10.4f} {event['end_time']:10.4f} "
                   f"{event['duration']:10.4f} {event['frames']:8d} "
                   f"{event['V_start']:8.2f} {event['V_peak']:8.2f} {event['V_end']:8.2f} "
                   f"{event['peak_energy']:12.4f} {event['integrated_energy']:12.4f}\n")
    
    print(f"  Saved: {output_path}")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    print("\n" + "#"*60)
    print("# AVALANCHE EVENT DETECTOR")
    print("#"*60)
    
    # Compute frame-difference energy and CV in single pass
    energy_raw, cv_trace, fps, times = compute_frame_difference_energy_and_cv(VIDEO_PATH, ROIS)
    
    print(f"\nFPS: {fps:.2f}")
    print(f"HP_WINDOW_S: {HP_WINDOW_S} s ({int(HP_WINDOW_S*fps)} frames)")
    print(f"MAD_WINDOW_S: {MAD_WINDOW_S} s ({int(MAD_WINDOW_S*fps)} frames)")
    print(f"MIN_EVENT_DURATION: {MIN_EVENT_DURATION} frames")
    
    # Apply high-pass filter to remove slow trends
    energy_hp, trend = apply_highpass_filter(
        energy_raw, fps, window_s=HP_WINDOW_S, clip_negative=HP_CLIP_NEG
    )
    
    print(f"\nHigh-pass filter applied:")
    print(f"  Raw energy range: [{np.min(energy_raw):.4f}, {np.max(energy_raw):.4f}]")
    print(f"  HP energy range: [{np.min(energy_hp):.4f}, {np.max(energy_hp):.4f}]")
    print(f"  Trend range: [{np.min(trend):.4f}, {np.max(trend):.4f}]")
    
    # Create voltage mapping: 0 -> V_max -> 0 over full video
    n_samples = len(energy_hp)
    half = n_samples // 2
    voltage_up = np.linspace(0, V_MAX, half, endpoint=False)
    voltage_down = np.linspace(V_MAX, 0, n_samples - half)
    voltages = np.concatenate([voltage_up, voltage_down])
    
    # K sweep: detect events for multiple K values
    print(f"\n{'='*60}")
    print(f"K SWEEP: Testing multiple threshold values")
    print(f"{'='*60}")
    
    all_results = []
    for K in K_LIST:
        # Detect events
        events, threshold = detect_avalanche_events(
            energy_hp, times, fps, voltages, K=K, min_duration=MIN_EVENT_DURATION,
            use_local_mad=USE_LOCAL_MAD, mad_window_s=MAD_WINDOW_S
        )
        
        # Analyze events
        stats = analyze_events(events, times, n_cycles=1)
        
        all_results.append({
            'K': K,
            'events': events,
            'threshold': threshold,
            'stats': stats
        })
    
    # Print K sweep summary
    print(f"\n{'='*60}")
    print(f"K SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'K':>6} {'N_events':>10} {'Events/cycle':>14} {'Median_dur(s)':>15}")
    print(f"{'-'*60}")
    for res in all_results:
        if res['stats']:
            print(f"{res['K']:6.1f} {res['stats']['n_events']:10d} "
                  f"{res['stats']['events_per_cycle']:14.1f} "
                  f"{res['stats']['median_duration']:15.4f}")
        else:
            print(f"{res['K']:6.1f} {0:10d} {0:14.1f} {'N/A':>15}")
    
    # Use primary K_THRESHOLD for detailed plots
    primary_result = next(r for r in all_results if r['K'] == K_THRESHOLD)
    events = primary_result['events']
    threshold = primary_result['threshold']
    stats = primary_result['stats']
    
    # Plot results
    plot_energy_trace_with_events(
        times, energy_raw, energy_hp, events, threshold, voltages, OUTPUT_DIR, K=K_THRESHOLD
    )
    plot_event_histograms(stats, OUTPUT_DIR)
    
    # Create spatial locality plots for top N events
    create_spatial_locality_plots(VIDEO_PATH, events, OUTPUT_DIR, n_events=N_SPATIAL_EVENTS)
    
    # Create CV coincidence plot
    plot_cv_coincidence(times, voltages, cv_trace, events, OUTPUT_DIR)
    
    # Save event list
    save_event_list(events, stats, OUTPUT_DIR)
    
    print("\n" + "#"*60)
    print("# ANALYSIS COMPLETE")
    print("#"*60)
    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print()


if __name__ == "__main__":
    main()
