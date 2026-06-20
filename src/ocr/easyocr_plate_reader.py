import re
from pathlib import Path
from collections import Counter

import cv2
import easyocr
import numpy as np


STATE_CODES = {
    "DL", "HR", "UP", "RJ", "PB", "MH", "GJ", "KA", "TN", "KL",
    "AP", "TS", "TG", "WB", "BR", "MP", "CH", "UK", "HP", "OD",
    "CG", "GA", "PY", "TR", "SK", "AS", "JH", "JK", "LA", "BH"
}

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


reader = easyocr.Reader(["en"], gpu=False)


def clean_text(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def correct_plate_format(text):
    """
    Tries to correct common OCR confusions using Indian plate structure:
    AA00AA0000 or AA00A0000
    """

    text = clean_text(text)

    letter_fix = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "4": "A",
        "5": "S",
        "6": "G",
        "8": "B"
    }

    digit_fix = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6"
    }

    def apply_pattern(candidate, pattern):
        output = ""

        for ch, expected in zip(candidate, pattern):
            if expected == "L":
                output += letter_fix.get(ch, ch)
            else:
                output += digit_fix.get(ch, ch)

        return output

    candidates = []

    if len(text) == 10:
        candidates.append(apply_pattern(text, "LLDDLLDDDD"))

    if len(text) == 9:
        candidates.append(apply_pattern(text, "LLDDLDDDD"))

    candidates.append(text)

    best = candidates[0]

    for candidate in candidates:
        if len(candidate) >= 2 and candidate[:2] in STATE_CODES:
            best = candidate
            break

    return best


def plate_score(text, confidence):
    text = correct_plate_format(text)

    score = confidence

    if len(text) in [9, 10]:
        score += 0.25

    if len(text) >= 2 and text[:2] in STATE_CODES:
        score += 0.30

    if re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}", text):
        score += 0.50

    return score


def crop_largest_bright_region(image_bgr):
    """
    If crop contains black frame/background, extract the white plate region.
    """

    h, w = image_bgr.shape[:2]

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, mask = cv2.threshold(
        gray,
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

        candidates.append((area, x, y, cw, ch))

    if not candidates:
        return image_bgr

    candidates.sort(reverse=True)

    _, x, y, cw, ch = candidates[0]

    pad_x = int(cw * 0.03)
    pad_y = int(ch * 0.12)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    return image_bgr[y1:y2, x1:x2]


def remove_left_ind_strip(image_bgr, ratio):
    h, w = image_bgr.shape[:2]

    if w / max(h, 1) < 2.5:
        return image_bgr

    cut = int(w * ratio)

    return image_bgr[:, cut:]


def enhance_plate(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def add_margin(image_bgr):
    h, w = image_bgr.shape[:2]

    pad_x = max(8, int(w * 0.04))
    pad_y = max(6, int(h * 0.15))

    return cv2.copyMakeBorder(
        image_bgr,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )


def build_ocr_candidates(plate_bgr):
    base = crop_largest_bright_region(plate_bgr)

    candidates = []

    for strip_ratio in [0.00, 0.06, 0.09, 0.12]:
        crop = remove_left_ind_strip(base.copy(), strip_ratio)
        crop = add_margin(crop)

        candidates.append(crop)
        candidates.append(enhance_plate(crop))

    return candidates


def read_plate_easyocr(plate_bgr, debug_dir=None, prefix="plate"):
    """
    Input:
        plate_bgr: cropped license plate image from detector

    Output:
        best_text, best_confidence
    """

    candidates = build_ocr_candidates(plate_bgr)

    results = []

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

    for idx, crop in enumerate(candidates):
        if debug_dir is not None:
            cv2.imwrite(str(debug_dir / f"{prefix}_candidate_{idx}.jpg"), crop)

        ocr_result = reader.readtext(
            crop,
            allowlist=ALLOWLIST,
            detail=1,
            paragraph=False
        )

        if not ocr_result:
            continue

        # Sort text fragments left-to-right
        ocr_result = sorted(
            ocr_result,
            key=lambda item: item[0][0][0]
        )

        raw_text = ""
        confidences = []

        for _, text, conf in ocr_result:
            raw_text += clean_text(text)
            confidences.append(float(conf))

        if not raw_text:
            continue

        avg_conf = sum(confidences) / len(confidences)

        cleaned = correct_plate_format(raw_text)
        score = plate_score(cleaned, avg_conf)

        results.append((score, cleaned, avg_conf))

    if not results:
        return "", 0.0

    results.sort(reverse=True)

    _, best_text, best_conf = results[0]

    return best_text, best_conf