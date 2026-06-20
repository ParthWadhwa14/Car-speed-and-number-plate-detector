from ultralytics import YOLO
import cv2
from pathlib import Path
from collections import defaultdict, deque
import numpy as np
import math


VIDEO_PATH = "data/input/traffic.mp4"
OUTPUT_PATH = "outputs/homography_speed_output.mp4"

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

SMOOTHING_WINDOW = 8
MAX_REASONABLE_SPEED = 180

# IMPORTANT:
# Change these 4 points according to your video.
# Order: top-left, top-right, bottom-right, bottom-left
SOURCE_POINTS = np.float32([
    [500, 300],
    [900, 300],
    [1200, 700],
    [250, 700]
])

# Real-world top-down rectangle dimensions
# Example: selected road patch is 20 meters wide and 40 meters long
ROAD_WIDTH_METERS = 20
ROAD_LENGTH_METERS = 40

# In transformed space, 1 meter = 20 pixels
SCALE = 20

DESTINATION_POINTS = np.float32([
    [0, 0],
    [ROAD_WIDTH_METERS * SCALE, 0],
    [ROAD_WIDTH_METERS * SCALE, ROAD_LENGTH_METERS * SCALE],
    [0, ROAD_LENGTH_METERS * SCALE]
])

previous_world_positions = {}
speed_history = defaultdict(lambda: deque(maxlen=SMOOTHING_WINDOW))


def transform_point(point, matrix):
    px, py = point
    src = np.array([[[px, py]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, matrix)
    return dst[0][0]


def calculate_speed(prev_world, curr_world, fps):
    x1, y1 = prev_world
    x2, y2 = curr_world

    pixel_distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    # transformed pixels → meters
    meters_distance = pixel_distance / SCALE

    time_seconds = 1 / fps

    speed_mps = meters_distance / time_seconds
    speed_kmph = speed_mps * 3.6

    return speed_kmph


def main():
    Path("outputs").mkdir(exist_ok=True)

    model = YOLO("yolov8n.pt")

    homography_matrix = cv2.getPerspectiveTransform(
        SOURCE_POINTS,
        DESTINATION_POINTS
    )

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    while True:
        success, frame = cap.read()

        if not success:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        # Draw calibration polygon
        pts = SOURCE_POINTS.astype(int)
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 255), thickness=2)

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if cls_id not in VEHICLE_CLASSES:
                    continue

                if confidence < 0.4:
                    continue

                if box.id is None:
                    continue

                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Bottom-center point touches road, best for speed
                image_point = (
                    int((x1 + x2) / 2),
                    int(y2)
                )

                world_point = transform_point(image_point, homography_matrix)

                speed_text = "calculating"

                if track_id in previous_world_positions:
                    raw_speed = calculate_speed(
                        previous_world_positions[track_id],
                        world_point,
                        fps
                    )

                    if raw_speed < MAX_REASONABLE_SPEED:
                        speed_history[track_id].append(raw_speed)

                    if len(speed_history[track_id]) > 0:
                        avg_speed = sum(speed_history[track_id]) / len(speed_history[track_id])
                        speed_text = f"{avg_speed:.1f} km/h"

                previous_world_positions[track_id] = world_point

                label = f"{VEHICLE_CLASSES[cls_id]} #{track_id} | {speed_text}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, image_point, 5, (0, 255, 255), -1)

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        writer.write(frame)

    cap.release()
    writer.release()

    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()