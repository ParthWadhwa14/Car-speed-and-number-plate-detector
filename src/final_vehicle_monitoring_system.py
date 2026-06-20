from pathlib import Path
from collections import defaultdict, deque, Counter
import math
import csv
import sys
import re

import cv2
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from ocr.easyocr_plate_reader import read_plate_easyocr


# ============================================================
# PATH CONFIG
# ============================================================

VIDEO_PATH = "data/input/traffic.mp4"

VEHICLE_MODEL_PATH = "yolov8n.pt"
PLATE_MODEL_PATH = "models/license_plate_detector.pt"

OUTPUT_VIDEO_PATH = "outputs/final_vehicle_monitoring_output.mp4"
OUTPUT_CSV_PATH = "outputs/final_vehicle_monitoring_report.csv"

DEBUG_DIR = Path("outputs/final_debug")
DEBUG_CROP_DIR = DEBUG_DIR / "plate_crops"
DEBUG_FRAME_DIR = DEBUG_DIR / "frames"


# ============================================================
# DEBUG CONFIG
# ============================================================

SAVE_DEBUG_IMAGES = True
DEBUG_EVERY_N_FRAMES = 50
DEBUG_MAX_CROPS = 200

# Set this to a number like 300 for quick testing.
# Set to None for full video.
MAX_FRAMES = None


# ============================================================
# DETECTION CONFIG
# ============================================================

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

VEHICLE_CONFIDENCE_THRESHOLD = 0.35

# Lowered because plates are small in full-frame traffic video.
PLATE_CONFIDENCE_THRESHOLD = 0.10

# Important: bigger image size helps YOLO detect small plates.
PLATE_IMGSZ = 1280

MIN_PLATE_WIDTH = 20
MIN_PLATE_HEIGHT = 8

# OCR every N frames per assigned plate.
OCR_EVERY_N_FRAMES = 5

# Reject weak EasyOCR results.
MIN_OCR_CONFIDENCE = 0.25


# ============================================================
# TRACK FILTERING CONFIG
# ============================================================

# This fixes your "too many vehicles" problem.
# Short track fragments will not be written to final CSV.
MIN_REPORT_TRACK_FRAMES = 30
MIN_REPORT_MOVEMENT_PIXELS = 40


# ============================================================
# SPEED CONFIG
# ============================================================

MAX_REASONABLE_SPEED = 180
MIN_VALID_SPEED = 2
MAX_VALID_SPEED = 140

POSITION_HISTORY_LENGTH = 10
SPEED_SMOOTHING_WINDOW = 8
SCALE_SMOOTHING_WINDOW = 8

MIN_SPEED_TRACK_FRAMES = 15
MIN_SPEED_MOVEMENT_PIXELS = 25


# ============================================================
# INDIAN PLATE FORMAT CONFIG
# ============================================================

STATE_CODES = {
    "DL", "HR", "UP", "RJ", "PB", "MH", "GJ", "KA", "TN", "KL",
    "AP", "TS", "TG", "WB", "BR", "MP", "CH", "UK", "HP", "OD",
    "CG", "GA", "PY", "TR", "SK", "AS", "JH", "JK", "LA", "BH"
}

INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{3,4}$")


# ============================================================
# STATE STORAGE
# ============================================================

position_history = defaultdict(lambda: deque(maxlen=POSITION_HISTORY_LENGTH))
speed_history = defaultdict(lambda: deque(maxlen=SPEED_SMOOTHING_WINDOW))
scale_history = defaultdict(lambda: deque(maxlen=SCALE_SMOOTHING_WINDOW))

vehicle_last_speed = {}
vehicle_last_class = {}

track_first_position = {}
track_last_position = {}
track_frame_count = defaultdict(int)

plate_votes = defaultdict(Counter)
plate_last_text = {}
plate_last_confidence = defaultdict(float)
plate_read_count = defaultdict(int)

debug_crop_count = 0


# ============================================================
# BASIC UTILS
# ============================================================

def get_yolo_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clip_box(x1, y1, x2, y2, width, height):
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))

    return x1, y1, x2, y2


def add_padding_to_box(box, image_width, image_height, padding_ratio=0.08):
    x1, y1, x2, y2 = box

    box_w = x2 - x1
    box_h = y2 - y1

    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)

    return clip_box(
        x1 - pad_x,
        y1 - pad_y,
        x2 + pad_x,
        y2 + pad_y,
        image_width,
        image_height
    )


def box_center(box):
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def draw_label(frame, text, x, y, color=(0, 255, 0)):
    cv2.putText(
        frame,
        text,
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


# ============================================================
# SPEED FUNCTIONS
# ============================================================

def calculate_speed(old_pos, new_pos, frame_gap, fps, pixels_per_meter):
    old_x, old_y = old_pos
    new_x, new_y = new_pos

    pixel_distance = math.sqrt((new_x - old_x) ** 2 + (new_y - old_y) ** 2)
    meters_distance = pixel_distance / pixels_per_meter

    time_seconds = frame_gap / fps

    if time_seconds <= 0:
        return 0

    return meters_distance / time_seconds * 3.6


def get_movement_pixels(vehicle_id):
    if vehicle_id not in track_first_position or vehicle_id not in track_last_position:
        return 0

    first_x, first_y = track_first_position[vehicle_id]
    last_x, last_y = track_last_position[vehicle_id]

    return math.sqrt((last_x - first_x) ** 2 + (last_y - first_y) ** 2)


def is_valid_speed_track(vehicle_id, speed):
    movement_pixels = get_movement_pixels(vehicle_id)

    if track_frame_count[vehicle_id] < MIN_SPEED_TRACK_FRAMES:
        return False

    if movement_pixels < MIN_SPEED_MOVEMENT_PIXELS:
        return False

    if not (MIN_VALID_SPEED <= speed <= MAX_VALID_SPEED):
        return False

    return True


# ============================================================
# PLATE FORMAT FILTERING
# ============================================================

def clean_plate_text(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def is_reasonable_plate_text(text):
    text = clean_plate_text(text)

    if len(text) < 8 or len(text) > 10:
        return False

    if len(text) >= 2 and text[:2] not in STATE_CODES:
        return False

    digit_count = sum(ch.isdigit() for ch in text)
    letter_count = sum(ch.isalpha() for ch in text)

    if digit_count < 4:
        return False

    if letter_count < 2:
        return False

    return True


def plate_format_bonus(text):
    text = clean_plate_text(text)

    bonus = 0.0

    if len(text) in [9, 10]:
        bonus += 0.20

    if len(text) >= 2 and text[:2] in STATE_CODES:
        bonus += 0.30

    if INDIAN_PLATE_REGEX.fullmatch(text):
        bonus += 0.50

    return bonus


def get_best_plate(vehicle_id):
    if vehicle_id not in plate_votes or len(plate_votes[vehicle_id]) == 0:
        return ""

    return plate_votes[vehicle_id].most_common(1)[0][0]


def get_top_plate_votes(vehicle_id, top_k=3):
    if vehicle_id not in plate_votes:
        return ""

    items = plate_votes[vehicle_id].most_common(top_k)

    return "; ".join([f"{text}:{score:.2f}" for text, score in items])


# ============================================================
# FULL-FRAME PLATE DETECTION
# ============================================================

def detect_plates_full_frame(frame, plate_model, yolo_device):
    """
    Important change:
    Plate detection happens on the full frame, not inside each vehicle crop.

    This makes small plates easier to detect and avoids losing context.
    """

    frame_h, frame_w = frame.shape[:2]

    results = plate_model(
        frame,
        conf=PLATE_CONFIDENCE_THRESHOLD,
        imgsz=PLATE_IMGSZ,
        verbose=False,
        device=yolo_device
    )[0]

    plate_detections = []

    if results.boxes is None:
        return plate_detections

    for box in results.boxes:
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, frame_w, frame_h)

        box_w = x2 - x1
        box_h = y2 - y1

        if box_w < MIN_PLATE_WIDTH or box_h < MIN_PLATE_HEIGHT:
            continue

        aspect_ratio = box_w / max(box_h, 1)

        # License plates are usually wide rectangles.
        if aspect_ratio < 1.5 or aspect_ratio > 8.5:
            continue

        plate_detections.append({
            "box": (x1, y1, x2, y2),
            "confidence": confidence,
            "center": box_center((x1, y1, x2, y2)),
            "area": box_w * box_h
        })

    return plate_detections


def assign_plate_to_vehicle(vehicle_box, plate_detections):
    """
    Assign a full-frame plate detection to a vehicle if its center lies inside the vehicle box.
    """

    vx1, vy1, vx2, vy2 = vehicle_box

    best_plate = None
    best_score = -1

    vehicle_h = max(vy2 - vy1, 1)

    for plate in plate_detections:
        px, py = plate["center"]

        inside_vehicle = (
            vx1 <= px <= vx2 and
            vy1 <= py <= vy2
        )

        if not inside_vehicle:
            continue

        # Prefer confident detections, and plates located lower in the vehicle box.
        vertical_position = (py - vy1) / vehicle_h
        score = plate["confidence"] + 0.15 * vertical_position

        if score > best_score:
            best_score = score
            best_plate = plate

    return best_plate


# ============================================================
# OCR
# ============================================================

def run_ocr_for_track(vehicle_id, frame_number, plate_crop):
    global debug_crop_count

    if frame_number % OCR_EVERY_N_FRAMES != 0:
        return None

    try:
        debug_dir = None

        if SAVE_DEBUG_IMAGES and debug_crop_count < DEBUG_MAX_CROPS:
            debug_dir = DEBUG_CROP_DIR / f"track_{vehicle_id}"
            debug_crop_count += 1

        text, confidence = read_plate_easyocr(
            plate_crop,
            debug_dir=debug_dir,
            prefix=f"frame_{frame_number}"
        )

        text = clean_plate_text(text)

        if confidence < MIN_OCR_CONFIDENCE:
            return None

        if not is_reasonable_plate_text(text):
            return None

        vote_weight = confidence + plate_format_bonus(text)

        plate_votes[vehicle_id][text] += vote_weight
        plate_last_text[vehicle_id] = text
        plate_last_confidence[vehicle_id] = confidence
        plate_read_count[vehicle_id] += 1

        return text

    except Exception as error:
        print(f"OCR failed for vehicle #{vehicle_id}: {error}")
        return None


# ============================================================
# CSV REPORT
# ============================================================

def should_report_vehicle(vehicle_id):
    frames = track_frame_count[vehicle_id]
    movement = get_movement_pixels(vehicle_id)
    plate = get_best_plate(vehicle_id)

    if frames < MIN_REPORT_TRACK_FRAMES:
        return False

    if movement < MIN_REPORT_MOVEMENT_PIXELS and not plate:
        return False

    return True


def save_csv_report():
    all_vehicle_ids = sorted(track_frame_count.keys())

    rows = []

    for vehicle_id in all_vehicle_ids:
        if not should_report_vehicle(vehicle_id):
            continue

        speed = vehicle_last_speed.get(vehicle_id, None)

        if speed is not None and is_valid_speed_track(vehicle_id, speed):
            speed_value = round(speed, 2)
        else:
            speed_value = ""

        final_plate = get_best_plate(vehicle_id)

        rows.append([
            vehicle_id,
            vehicle_last_class.get(vehicle_id, "unknown"),
            final_plate,
            speed_value,
            track_frame_count[vehicle_id],
            round(get_movement_pixels(vehicle_id), 2),
            plate_read_count[vehicle_id],
            get_top_plate_votes(vehicle_id)
        ])

    with open(OUTPUT_CSV_PATH, "w", newline="") as file:
        writer_csv = csv.writer(file)

        writer_csv.writerow([
            "vehicle_id",
            "vehicle_class",
            "final_plate",
            "estimated_speed_kmph",
            "frames_tracked",
            "movement_pixels",
            "ocr_reads",
            "top_plate_votes"
        ])

        writer_csv.writerows(rows)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    Path("outputs").mkdir(exist_ok=True)

    if SAVE_DEBUG_IMAGES:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        DEBUG_CROP_DIR.mkdir(parents=True, exist_ok=True)
        DEBUG_FRAME_DIR.mkdir(parents=True, exist_ok=True)

    if not Path(PLATE_MODEL_PATH).exists():
        raise FileNotFoundError(f"Plate model not found: {PLATE_MODEL_PATH}")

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

    yolo_device = get_yolo_device()
    print(f"Using YOLO device: {yolo_device}")

    print("Loading vehicle model...")
    vehicle_model = YOLO(VEHICLE_MODEL_PATH)

    print("Loading your trained license plate detector...")
    plate_model = YOLO(PLATE_MODEL_PATH)

    frame_number = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if MAX_FRAMES is not None and frame_number >= MAX_FRAMES:
            break

        # ----------------------------------------------------
        # 1. Detect plates on full frame using YOUR trained YOLO model
        # ----------------------------------------------------

        plate_detections = detect_plates_full_frame(
            frame,
            plate_model,
            yolo_device
        )

        for plate in plate_detections:
            px1, py1, px2, py2 = plate["box"]
            cv2.rectangle(
                frame,
                (px1, py1),
                (px2, py2),
                (255, 0, 0),
                2
            )

        # ----------------------------------------------------
        # 2. Detect + track vehicles
        # ----------------------------------------------------

        vehicle_results = vehicle_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=VEHICLE_CONFIDENCE_THRESHOLD,
            verbose=False,
            device=yolo_device
        )[0]

        if vehicle_results.boxes is not None:
            for vehicle_box in vehicle_results.boxes:
                if vehicle_box.id is None:
                    continue

                cls_id = int(vehicle_box.cls[0])
                confidence = float(vehicle_box.conf[0])

                if cls_id not in VEHICLE_CLASSES:
                    continue

                if confidence < VEHICLE_CONFIDENCE_THRESHOLD:
                    continue

                track_id = int(vehicle_box.id[0])
                vehicle_class = VEHICLE_CLASSES[cls_id]
                vehicle_last_class[track_id] = vehicle_class

                x1, y1, x2, y2 = map(int, vehicle_box.xyxy[0])
                x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, width, height)

                # ------------------------------------------------
                # 3. Speed estimation
                # ------------------------------------------------

                box_width_pixels = max(x2 - x1, 1)
                real_width_meters = AVERAGE_WIDTH_METERS[vehicle_class]
                current_pixels_per_meter = box_width_pixels / real_width_meters

                scale_history[track_id].append(current_pixels_per_meter)
                pixels_per_meter = sum(scale_history[track_id]) / len(scale_history[track_id])

                current_position = (
                    int((x1 + x2) / 2),
                    int(y2)
                )

                track_frame_count[track_id] += 1

                if track_id not in track_first_position:
                    track_first_position[track_id] = current_position

                track_last_position[track_id] = current_position

                position_history[track_id].append((frame_number, current_position))

                speed_text = "speed: calculating"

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

                # ------------------------------------------------
                # 4. Assign plate detection to this vehicle
                # ------------------------------------------------

                assigned_plate = assign_plate_to_vehicle(
                    (x1, y1, x2, y2),
                    plate_detections
                )

                if assigned_plate is not None:
                    px1, py1, px2, py2 = assigned_plate["box"]

                    crop_x1, crop_y1, crop_x2, crop_y2 = add_padding_to_box(
                        (px1, py1, px2, py2),
                        width,
                        height,
                        padding_ratio=0.12
                    )

                    plate_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                    if plate_crop.size > 0:
                        ocr_text = run_ocr_for_track(
                            track_id,
                            frame_number,
                            plate_crop
                        )

                        if ocr_text is not None:
                            cv2.putText(
                                frame,
                                ocr_text,
                                (px1, min(py2 + 22, height - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (255, 0, 0),
                                2
                            )

                # ------------------------------------------------
                # 5. Draw vehicle result
                # ------------------------------------------------

                final_plate_for_display = get_best_plate(track_id)

                if not final_plate_for_display:
                    final_plate_for_display = "plate: scanning"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    current_position,
                    4,
                    (0, 255, 255),
                    -1
                )

                label = (
                    f"{vehicle_class} #{track_id} | "
                    f"{speed_text} | "
                    f"{final_plate_for_display}"
                )

                draw_label(frame, label, x1, y1)

        if SAVE_DEBUG_IMAGES and frame_number % DEBUG_EVERY_N_FRAMES == 0:
            cv2.imwrite(
                str(DEBUG_FRAME_DIR / f"frame_{frame_number:06d}.jpg"),
                frame
            )

        writer.write(frame)
        frame_number += 1

        if frame_number % 100 == 0:
            print(
                f"Processed {frame_number} frames | "
                f"plate detections this frame: {len(plate_detections)}"
            )

    cap.release()
    writer.release()

    save_csv_report()

    print(f"Output video saved to: {OUTPUT_VIDEO_PATH}")
    print(f"CSV report saved to: {OUTPUT_CSV_PATH}")

    if SAVE_DEBUG_IMAGES:
        print(f"Debug frames saved to: {DEBUG_FRAME_DIR}")
        print(f"Debug OCR crops saved to: {DEBUG_CROP_DIR}")


if __name__ == "__main__":
    main()