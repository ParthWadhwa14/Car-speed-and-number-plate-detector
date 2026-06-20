from ultralytics import YOLO
import cv2
from pathlib import Path
from collections import defaultdict, deque
import math


VIDEO_PATH = "data/input/traffic.mp4"
OUTPUT_PATH = "outputs/continuous_speed_output.mp4"

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# Tune this according to your video
PIXELS_PER_METER = 20

# Number of recent speed values used for smoothing
SMOOTHING_WINDOW = 8

previous_positions = {}
speed_history = defaultdict(lambda: deque(maxlen=SMOOTHING_WINDOW))


def calculate_speed(prev_pos, curr_pos, fps):
    x1, y1 = prev_pos
    x2, y2 = curr_pos

    pixel_distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    meters_distance = pixel_distance / PIXELS_PER_METER

    time_seconds = 1 / fps

    speed_mps = meters_distance / time_seconds
    speed_kmph = speed_mps * 3.6

    return speed_kmph


def main():
    Path("outputs").mkdir(exist_ok=True)

    model = YOLO("yolov8n.pt")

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

                # Use bottom-center point of vehicle, better than box center
                curr_x = int((x1 + x2) / 2)
                curr_y = int(y2)

                curr_pos = (curr_x, curr_y)

                speed_text = "calculating"

                if track_id in previous_positions:
                    raw_speed = calculate_speed(
                        previous_positions[track_id],
                        curr_pos,
                        fps
                    )

                    # Ignore unrealistic sudden jumps caused by tracking errors
                    if raw_speed < 180:
                        speed_history[track_id].append(raw_speed)

                    if len(speed_history[track_id]) > 0:
                        avg_speed = sum(speed_history[track_id]) / len(speed_history[track_id])
                        speed_text = f"{avg_speed:.1f} km/h"

                previous_positions[track_id] = curr_pos

                label = f"{VEHICLE_CLASSES[cls_id]} #{track_id} | {speed_text}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.circle(frame, curr_pos, 5, (0, 255, 255), -1)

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