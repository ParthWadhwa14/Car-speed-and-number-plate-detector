from pathlib import Path
import re

import cv2
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from train_crnn_synthetic import (
    AttentionOCR,
    CHARS,
    PAD_IDX,
    SOS_IDX,
    EOS_IDX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OUTPUT_SEQ_LEN,
    NUM_CLASSES,
    IDX_TO_CHAR,
    get_device
)


# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = Path("data/test_images/License.png")

PLATE_DETECTOR_PATH = Path("models/license_plate_detector.pt")
OCR_MODEL_PATH = Path("models/attention_ocr_synthetic_best.pth")

OUTPUT_DIR = Path("outputs/real_plate_inference")

DETECTOR_CONF = 0.25

# If YOLO detector fails, you can manually set:
# MANUAL_CROP_BOX = (x1, y1, x2, y2)
MANUAL_CROP_BOX = None

REMOVE_IND_STRIP = True
IND_STRIP_RATIO = 0.12

CROP_PADDING_RATIO = 0.08


# ============================================================
# OCR DECODING
# ============================================================

def decode_prediction(logits):
    preds = logits.argmax(dim=2)[0]

    text = ""

    for idx in preds.tolist():
        if idx == EOS_IDX:
            break

        if idx in [PAD_IDX, SOS_IDX]:
            continue

        text += IDX_TO_CHAR.get(idx, "")

    text = re.sub(r"[^A-Z0-9]", "", text.upper())

    return text


# ============================================================
# PLATE DETECTION / CROPPING
# ============================================================

def clip_box(x1, y1, x2, y2, image_width, image_height):
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))

    return x1, y1, x2, y2


def add_padding_to_box(box, image_width, image_height, padding_ratio=0.08):
    x1, y1, x2, y2 = box

    box_w = x2 - x1
    box_h = y2 - y1

    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)

    x1 -= pad_x
    y1 -= pad_y
    x2 += pad_x
    y2 += pad_y

    return clip_box(x1, y1, x2, y2, image_width, image_height)


def detect_plate_crop(image_bgr):
    image_height, image_width = image_bgr.shape[:2]

    if MANUAL_CROP_BOX is not None:
        x1, y1, x2, y2 = MANUAL_CROP_BOX
        x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, image_width, image_height)
        crop = image_bgr[y1:y2, x1:x2]
        return crop, (x1, y1, x2, y2)

    detector = YOLO(str(PLATE_DETECTOR_PATH))

    results = detector(
        image_bgr,
        conf=DETECTOR_CONF,
        verbose=False
    )[0]

    if results.boxes is None or len(results.boxes) == 0:
        raise RuntimeError(
            "No license plate detected. "
            "Try lowering DETECTOR_CONF or set MANUAL_CROP_BOX manually."
        )

    best_box = None
    best_score = -1

    for box in results.boxes:
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        area = max(0, x2 - x1) * max(0, y2 - y1)
        score = confidence * area

        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)

    x1, y1, x2, y2 = add_padding_to_box(
        best_box,
        image_width,
        image_height,
        CROP_PADDING_RATIO
    )

    crop = image_bgr[y1:y2, x1:x2]

    return crop, (x1, y1, x2, y2)


# ============================================================
# CROP CLEANING
# ============================================================

def crop_inner_white_plate(plate_bgr):
    """
    Removes large black external frame/background when possible.
    Keeps the white plate region.
    """

    h, w = plate_bgr.shape[:2]

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

    # White/light plate background mask
    _, mask = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        aspect_ratio = cw / max(ch, 1)

        if area < 0.15 * w * h:
            continue

        if aspect_ratio < 2.0:
            continue

        candidates.append((area, x, y, cw, ch))

    if not candidates:
        return plate_bgr

    candidates.sort(reverse=True)
    _, x, y, cw, ch = candidates[0]

    pad_x = int(cw * 0.03)
    pad_y = int(ch * 0.08)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    return plate_bgr[y1:y2, x1:x2]


def remove_ind_strip_if_present(plate_bgr):
    """
    Current synthetic OCR model was not trained with IND strip/logo.
    So we remove the left strip from real Indian plates.
    """

    if not REMOVE_IND_STRIP:
        return plate_bgr

    h, w = plate_bgr.shape[:2]
    aspect_ratio = w / max(h, 1)

    # Indian plates are usually wide.
    # Remove left 10-12% where IND/logo usually appears.
    if aspect_ratio >= 3.0:
        cut = int(w * IND_STRIP_RATIO)
        plate_bgr = plate_bgr[:, cut:]

    return plate_bgr


def add_white_margin(plate_bgr):
    h, w = plate_bgr.shape[:2]

    pad_x = max(8, int(w * 0.04))
    pad_y = max(6, int(h * 0.12))

    padded = cv2.copyMakeBorder(
        plate_bgr,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    return padded


def clean_plate_crop_for_ocr(plate_bgr):
    cleaned = crop_inner_white_plate(plate_bgr)
    cleaned = remove_ind_strip_if_present(cleaned)
    cleaned = add_white_margin(cleaned)

    return cleaned


# ============================================================
# OCR MODEL
# ============================================================

def load_ocr_model(device):
    checkpoint = torch.load(OCR_MODEL_PATH, map_location="cpu")

    model = AttentionOCR(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def preprocess_for_ocr(plate_bgr):
    plate_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
    plate_pil = Image.fromarray(plate_rgb)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    tensor = transform(plate_pil).unsqueeze(0)

    return tensor


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    if not PLATE_DETECTOR_PATH.exists():
        raise FileNotFoundError(f"Plate detector not found: {PLATE_DETECTOR_PATH}")

    if not OCR_MODEL_PATH.exists():
        raise FileNotFoundError(f"OCR model not found: {OCR_MODEL_PATH}")

    image_bgr = cv2.imread(str(IMAGE_PATH))

    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {IMAGE_PATH}")

    plate_crop_raw, box = detect_plate_crop(image_bgr)

    x1, y1, x2, y2 = box

    annotated = image_bgr.copy()
    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.imwrite(str(OUTPUT_DIR / "detected_plate_box.jpg"), annotated)
    cv2.imwrite(str(OUTPUT_DIR / "plate_crop_raw.jpg"), plate_crop_raw)

    plate_crop_clean = clean_plate_crop_for_ocr(plate_crop_raw)

    cv2.imwrite(str(OUTPUT_DIR / "plate_crop_clean_for_ocr.jpg"), plate_crop_clean)

    device = get_device()
    print(f"Using device: {device}")

    model = load_ocr_model(device)

    image_tensor = preprocess_for_ocr(plate_crop_clean).to(device)

    with torch.no_grad():
        logits = model(image_tensor, decoder_inputs=None)

    predicted_text = decode_prediction(logits.cpu())

    print(f"Input image: {IMAGE_PATH}")
    print(f"Detected box: {box}")
    print(f"Predicted plate: {predicted_text}")

    print(f"Saved debug images to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()