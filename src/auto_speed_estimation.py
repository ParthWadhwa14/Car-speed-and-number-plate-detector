from ultralytics import YOLO
import cv2
from pathlib import Path
from collections import defaultdict, deque
import math
import csv


VIDEO_PATH = "data/input/traffic.mp4"
OUTPUT_VIDEO_PATH = "outputs/auto_speed_output.mp4"
OUTPUT_CSV_PATH = "outputs/vehicle_speeds.csv"

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

AVERAGE_WIDTH_METERS = {
    "car": 1.8,
    "motorcycle": 0.8,
    "bus": 2.5,
    "truck": 2.5
}

CONFIDENCE_THRESHOLD = 0.4

MAX_REASONABLE_SPEED = 180
MIN_VALID_SPEED = 2
MAX_VALID_SPEED = 120

POSITION_HISTORY_LENGTH = 10
SPEED_SMOOTHING_WINDOW = 8

# Track filtering
MIN_TRACK_FRAMES = 20
MIN_MOVEMENT_PIXELS = 30

position_history = defaultdict(lambda: deque(maxlen=POSITION_HISTORY_LENGTH))
speed_history = defaultdict(lambda: deque(maxlen=SPEED_SMOOTHING_WINDOW))

vehicle_last_speed = {}
vehicle_last_class = {}

track_first_position = {}
track_last_position = {}
track_frame_count = defaultdict(int)


def calculate_speed(old_pos, new_pos, frame_gap, fps, pixels_per_meter):
    old_x, old_y = old_pos
    new_x, new_y = new_pos

    pixel_distance = math.sqrt((new_x - old_x) ** 2 + (new_y - old_y) ** 2)
    meters_distance = pixel_distance / pixels_per_meter

    time_seconds = frame_gap / fps

    if time_seconds <= 0:
        return 0

    return meters_distance / time_seconds * 3.6


def draw_label(frame, text, x, y):
    cv2.putText(
        frame,
        text,
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )


def get_movement_pixels(vehicle_id):
    if vehicle_id not in track_first_position or vehicle_id not in track_last_position:
        return 0

    first_x, first_y = track_first_position[vehicle_id]
    last_x, last_y = track_last_position[vehicle_id]

    return math.sqrt((last_x - first_x) ** 2 + (last_y - first_y) ** 2)


def is_valid_track(vehicle_id, speed):
    movement_pixels = get_movement_pixels(vehicle_id)

    if track_frame_count[vehicle_id] < MIN_TRACK_FRAMES:
        return False

    if movement_pixels < MIN_MOVEMENT_PIXELS:
        return False

    if not (MIN_VALID_SPEED <= speed <= MAX_VALID_SPEED):
        return False

    return True


def main():
    Path("outputs").mkdir(exist_ok=True)

    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 30

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_number = 0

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

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                if box.id is None:
                    continue

                track_id = int(box.id[0])
                vehicle_class = VEHICLE_CLASSES[cls_id]
                vehicle_last_class[track_id] = vehicle_class

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                box_width_pixels = max(x2 - x1, 1)
                real_width_meters = AVERAGE_WIDTH_METERS[vehicle_class]
                pixels_per_meter = box_width_pixels / real_width_meters

                current_position = (
                    int((x1 + x2) / 2),
                    int(y2)
                )

                track_frame_count[track_id] += 1

                if track_id not in track_first_position:
                    track_first_position[track_id] = current_position

                track_last_position[track_id] = current_position

                position_history[track_id].append((frame_number, current_position))

                speed_text = "calculating"

                if len(position_history[track_id]) >= 2:
                    old_frame, old_position = position_history[track_id][0]
                    new_frame, new_position = position_history[track_id][-1]

                    frame_gap = new_frame - old_frame

                    if frame_gap > 0 and pixels_per_meter > 0:
                        raw_speed = calculate_speed(
                            old_position,
                            new_position,
                            frame_gap,
                            fps,
                            pixels_per_meter
                        )

                        if 0 <= raw_speed <= MAX_REASONABLE_SPEED:
                            speed_history[track_id].append(raw_speed)

                        if len(speed_history[track_id]) > 0:
                            avg_speed = sum(speed_history[track_id]) / len(speed_history[track_id])
                            vehicle_last_speed[track_id] = avg_speed
                            speed_text = f"{avg_speed:.1f} km/h"

                label = f"{vehicle_class} #{track_id} | {speed_text}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, current_position, 5, (0, 255, 255), -1)
                draw_label(frame, label, x1, y1)

        writer.write(frame)
        frame_number += 1

    cap.release()
    writer.release()

    valid_rows = []

    for vehicle_id, speed in vehicle_last_speed.items():
        if is_valid_track(vehicle_id, speed):
            valid_rows.append([
                vehicle_id,
                vehicle_last_class.get(vehicle_id, "unknown"),
                round(speed, 2),
                track_frame_count[vehicle_id],
                round(get_movement_pixels(vehicle_id), 2)
            ])

    with open(OUTPUT_CSV_PATH, "w", newline="") as file:
        writer_csv = csv.writer(file)
        writer_csv.writerow([
            "vehicle_id",
            "vehicle_class",
            "estimated_speed_kmph",
            "frames_tracked",
            "movement_pixels"
        ])
        writer_csv.writerows(valid_rows)

    print(f"Output video saved to: {OUTPUT_VIDEO_PATH}")
    print(f"CSV report saved to: {OUTPUT_CSV_PATH}")
    print(f"Valid vehicles saved: {len(valid_rows)}")


if __name__ == "__main__":
    main()