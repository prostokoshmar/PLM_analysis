# PLM Analysis: Line Profile Viewer

This is a small interactive tool to inspect pixel intensity profiles along a line in a polarization light microscope (PLM) video.

## Features
- Load a video file.
- Draw a line over the current frame.
- Drag the two line endpoints with the mouse.
- View the intensity profile along the line in a separate window.
- Step forward/backward through frames.

## Requirements

Install Python packages:

```bash
pip install opencv-python numpy
```

## Usage

From this folder:

```bash
python line_profile_viewer.py LAO_one_after_other_lines.mp4
```

Controls:
- Drag the small green/blue circles to move the line.
- Press `n` to go to the next frame.
- Press `p` to go to the previous frame.
- Press `q` to quit.
