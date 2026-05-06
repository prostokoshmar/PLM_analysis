import os
import json
import cv2

ROI_LIBRARY_PATH = "saved_rois.json"


def load_rois(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"ROI file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rois = data.get("rois", data)
    result = []
    for entry in rois:
        coords = entry.get("coords")
        if not coords or len(coords) != 4:
            continue
        name = entry.get("name", f"ROI {len(result)+1}")
        result.append({"name": name, "coords": tuple(map(int, coords))})
    if not result:
        raise ValueError("No valid ROIs found in file.")
    return result


def overlay_rois_on_video(
    video_path: str,
    output_path: str,
    rois: list[dict],
    color=(0, 255, 0),
    thickness=2,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        for roi in rois:
            x1, y1, x2, y2 = roi["coords"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                frame,
                roi["name"],
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        writer.write(frame)
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()
    writer.release()
    print(f"Overlay video saved to {output_path}")


if __name__ == "__main__":
    VIDEO_PATH = "LAO_gray_crop_4k_transform_only.mov"
    OUTPUT_PATH = "roi_overlay.mp4"

    rois = load_rois(ROI_LIBRARY_PATH)
    print(f"Loaded {len(rois)} ROI(s).")
    overlay_rois_on_video(VIDEO_PATH, OUTPUT_PATH, rois)
