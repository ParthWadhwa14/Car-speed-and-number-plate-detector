from pathlib import Path
import re

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from train_crnn_synthetic import (
    AttentionOCR,
    CHARS,
    PAD_IDX,
    SOS_IDX,
    EOS_IDX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    IDX_TO_CHAR,
    get_device,
)


# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = Path("data/test_images/plate_crop.jpg")

# Prefer fine-tuned real model if available, else synthetic model
FINETUNED_MODEL_PATH = Path("models/attention_ocr_pseudo_finetuned_best.pth")
SYNTHETIC_MODEL_PATH = Path("models/attention_ocr_synthetic_best.pth")

OUTPUT_DIR = Path("outputs/plate_crop_inference")

STATE_CODES = {
    "DL", "HR", "UP", "RJ", "PB", "MH", "GJ", "KA", "TN", "KL",
    "AP", "TS", "TG", "WB", "BR", "MP", "CH", "UK", "HP", "OD",
    "CG", "GA", "PY", "TR", "SK", "AS", "JH", "JK", "LA", "BH"
}


# ============================================================
# MODEL
# ============================================================

def choose_model_path():
    if FINETUNED_MODEL_PATH.exists():
        return FINETUNED_MODEL_PATH

    if SYNTHETIC_MODEL_PATH.exists():
        return SYNTHETIC_MODEL_PATH

    raise FileNotFoundError(
        "No OCR model found. Expected one of:\n"
        f"{FINETUNED_MODEL_PATH}\n"
        f"{SYNTHETIC_MODEL_PATH}"
    )


def load_ocr_model(device):
    model_path = choose_model_path()
    print(f"Using OCR model: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")

    model = AttentionOCR(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


# ============================================================
# DECODING
# ============================================================

def decode_prediction(logits):
    probs = torch.softmax(logits, dim=2)
    preds = probs.argmax(dim=2)[0]

    text = ""
    confidences = []

    for t, idx in enumerate(preds.tolist()):
        if idx == EOS_IDX:
            break

        if idx in [PAD_IDX, SOS_IDX]:
            continue

        text += IDX_TO_CHAR.get(idx, "")
        confidences.append(float(probs[0, t, idx]))

    text = re.sub(r"[^A-Z0-9]", "", text.upper())

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return text, avg_conf


def plate_format_score(text):
    """
    Gives extra score to Indian-style plate strings.
    Example: KA03MS7979
    """
    score = 0.0

    if len(text) in [9, 10]:
        score += 0.20

    if len(text) >= 2 and text[:2] in STATE_CODES:
        score += 0.25

    if re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}", text):
        score += 0.40

    return score


# ============================================================
# IMAGE CLEANING
# ============================================================

def crop_largest_bright_plate_region(image_bgr):
    """
    Input may contain black background around the plate.
    This extracts the largest bright rectangular plate-like region.
    """

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)

    _, mask = cv2.threshold(
        gray_blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        aspect = cw / max(ch, 1)

        if area < 0.08 * w * h:
            continue

        if aspect < 2.0:
            continue

        candidates.append((area, aspect, x, y, cw, ch))

    if not candidates:
        return image_bgr

    candidates.sort(reverse=True)
    _, _, x, y, cw, ch = candidates[0]

    pad_x = int(cw * 0.03)
    pad_y = int(ch * 0.12)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    return image_bgr[y1:y2, x1:x2]


def remove_left_logo_strip(plate_bgr, ratio):
    """
    Removes left IND/logo strip. Try multiple ratios during inference.
    """
    h, w = plate_bgr.shape[:2]

    if w / max(h, 1) < 2.5:
        return plate_bgr

    cut = int(w * ratio)
    return plate_bgr[:, cut:]


def enhance_plate(plate_bgr):
    """
    Improves contrast for real blurry crops.
    """

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Mild sharpening
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

    enhanced_bgr = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    return enhanced_bgr


def add_white_margin(plate_bgr):
    h, w = plate_bgr.shape[:2]

    pad_x = max(8, int(w * 0.04))
    pad_y = max(6, int(h * 0.15))

    return cv2.copyMakeBorder(
        plate_bgr,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )


def build_candidate_crops(image_bgr):
    """
    Creates multiple cleaned versions because real plates vary.
    We then OCR all versions and choose the best format/confidence result.
    """

    base = crop_largest_bright_plate_region(image_bgr)

    candidates = []

    for strip_ratio in [0.00, 0.06, 0.09, 0.12]:
        crop = remove_left_logo_strip(base.copy(), strip_ratio)
        crop = add_white_margin(crop)
        candidates.append((f"strip_{strip_ratio:.2f}_plain", crop))

        enhanced = enhance_plate(crop)
        candidates.append((f"strip_{strip_ratio:.2f}_enhanced", enhanced))

    return candidates


# ============================================================
# OCR PREPROCESS
# ============================================================

def preprocess_for_ocr(plate_bgr):
    plate_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
    plate_pil = Image.fromarray(plate_rgb)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    return transform(plate_pil).unsqueeze(0)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    image_bgr = cv2.imread(str(IMAGE_PATH))

    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {IMAGE_PATH}")

    device = get_device()
    print(f"Using device: {device}")

    model = load_ocr_model(device)

    candidates = build_candidate_crops(image_bgr)

    results = []

    for name, crop in candidates:
        save_path = OUTPUT_DIR / f"{name}.jpg"
        cv2.imwrite(str(save_path), crop)

        tensor = preprocess_for_ocr(crop).to(device)

        with torch.no_grad():
            logits = model(tensor, decoder_inputs=None)

        text, confidence = decode_prediction(logits.cpu())

        score = confidence + plate_format_score(text)

        results.append({
            "name": name,
            "text": text,
            "confidence": confidence,
            "score": score,
            "path": save_path
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    print("\nOCR candidates:")
    for item in results:
        print(
            f"{item['name']:24s} "
            f"pred={item['text']:12s} "
            f"conf={item['confidence']:.3f} "
            f"score={item['score']:.3f}"
        )

    best = results[0]

    print("\nBest prediction:")
    print(f"Plate: {best['text']}")
    print(f"Crop used: {best['path']}")
    print(f"Saved all debug crops to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()