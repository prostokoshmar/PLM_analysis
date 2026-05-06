#!/usr/bin/env python3
"""
Background Subtraction for PLM Domain Enhancement

This script subtracts a reference frame (at 70V, no domains) from all frames
to increase visibility of ferroelectric domains.

Usage:
    1. Edit PARAMETERS section below
    2. Run: python background_subtraction.py
"""

import cv2
import numpy as np
from pathlib import Path

# =============================================================================
# PARAMETERS - EDIT THESE VALUES
# =============================================================================

# Input video file
INPUT_VIDEO = "/Users/vladkovtunovych/Python_projects/PLM_analysis/LAO_gray_crop_4k_transform_only.mov"

# Output video file
OUTPUT_VIDEO = "output/LAO_enhanced_domains.mov"

# Reference frame number (frame at 70V with no domains)
# Set to None to manu◊ally select the frame
REFERENCE_FRAME = 135

# Output video codec (fourcc code)
# 'mp4v' for .mp4, 'avc1' for H.264 .mov, 'MJPG' for motion JPEG
OUTPUT_CODEC = 'avc1'

# Contrast enhancement after subtraction (1.0 = no enhancement)
CONTRAST_MULTIPLIER = 2.0

# Add constant to avoid negative values after subtraction
BRIGHTNESS_OFFSET = 128

# =============================================================================
# FUNCTIONS
# =============================================================================

def select_reference_frame(video_path):
    """
    Interactive selection of reference frame.
    Press SPACE to select current frame, ESC to exit.
    """
    print("\n" + "="*60)
    print("REFERENCE FRAME SELECTION")
    print("="*60)
    print("Instructions:")
    print("  - Use LEFT/RIGHT arrow keys to navigate frames")
    print("  - Press SPACE to select current frame as reference")
    print("  - Press ESC to cancel")
    print()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_frame_idx = 0
    selected_frame_idx = None
    
    cv2.namedWindow('Select Reference Frame (70V, no domains)', cv2.WINDOW_NORMAL)
    
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Display frame with info
        display_frame = frame.copy()
        text = f"Frame {current_frame_idx}/{total_frames-1}"
        cv2.putText(display_frame, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Select Reference Frame (70V, no domains)', display_frame)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == 27:  # ESC
            print("Selection cancelled")
            cap.release()
            cv2.destroyAllWindows()
            return None
        elif key == 32:  # SPACE
            selected_frame_idx = current_frame_idx
            print(f"Selected frame {selected_frame_idx} as reference")
            break
        elif key == 81 or key == 2:  # LEFT arrow
            current_frame_idx = max(0, current_frame_idx - 1)
        elif key == 83 or key == 3:  # RIGHT arrow
            current_frame_idx = min(total_frames - 1, current_frame_idx + 1)
    
    cap.release()
    cv2.destroyAllWindows()
    
    return selected_frame_idx


def get_reference_frame(video_path, frame_idx):
    """Get specific frame from video as reference."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"Cannot read frame {frame_idx}")
    
    return frame


def subtract_background(video_path, reference_frame, output_path, 
                       contrast=1.0, offset=128, codec='avc1'):
    """
    Subtract reference frame from all frames and save enhanced video.
    """
    print("\n" + "="*60)
    print("PROCESSING VIDEO")
    print("="*60)
    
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
    print(f"Output video: {output_path}")
    print(f"  Contrast multiplier: {contrast}")
    print(f"  Brightness offset: {offset}")
    print()
    
    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise IOError(f"Cannot create output video: {output_path}")
    
    # Convert reference to float for precise subtraction
    ref_float = reference_frame.astype(np.float32)
    
    # Process each frame
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to float
        frame_float = frame.astype(np.float32)
        
        # Subtract reference
        diff = frame_float - ref_float
        
        # Apply contrast enhancement
        diff = diff * contrast
        
        # Add offset to center at mid-gray
        enhanced = diff + offset
        
        # Clip to valid range [0, 255]
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        # Write frame
        out.write(enhanced)
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames...", end='\r')
    
    print(f"  Processed {frame_idx}/{total_frames} frames... Done!")
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\n✓ Enhanced video saved to: {output_path}")


def main():
    """Main processing pipeline."""
    print("\n" + "#"*60)
    print("# PLM BACKGROUND SUBTRACTION - DOMAIN ENHANCEMENT")
    print("#"*60)
    
    # Get reference frame
    if REFERENCE_FRAME is None:
        print("\nNo reference frame specified, launching interactive selection...")
        ref_frame_idx = select_reference_frame(INPUT_VIDEO)
        if ref_frame_idx is None:
            print("\nAborted.")
            return
    else:
        ref_frame_idx = REFERENCE_FRAME
        print(f"\nUsing frame {ref_frame_idx} as reference")
    
    # Load reference frame
    print(f"Loading reference frame {ref_frame_idx}...")
    reference_frame = get_reference_frame(INPUT_VIDEO, ref_frame_idx)
    
    # Optional: Show reference frame
    cv2.namedWindow('Reference Frame (will be subtracted)', cv2.WINDOW_NORMAL)
    cv2.imshow('Reference Frame (will be subtracted)', reference_frame)
    print("\nShowing reference frame. Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Process video
    subtract_background(
        INPUT_VIDEO, 
        reference_frame, 
        OUTPUT_VIDEO,
        contrast=CONTRAST_MULTIPLIER,
        offset=BRIGHTNESS_OFFSET,
        codec=OUTPUT_CODEC
    )
    
    print("\n" + "#"*60)
    print("# PROCESSING COMPLETE")
    print("#"*60)
    print(f"\nEnhanced video: {OUTPUT_VIDEO}")
    print("\nYou can now use this enhanced video for domain analysis.")
    print()


if __name__ == "__main__":
    main()
