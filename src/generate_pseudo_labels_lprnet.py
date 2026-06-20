import sys
import re
import csv
from pathlib import Path

import cv2
import torch
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDIAN_LPR_ROOT = PROJECT_ROOT / "data" / "Indian_LPR"

sys.path.append(str(INDIAN_LPR_ROOT))

from src.License_Plate_Recognition.model.LPRNet import build_lprnet
from src.License_Plate_Recognition.test_LPRNet import Greedy_Decode_inference


INPUT_DIR = PROJECT_ROOT / "data" / "pseudo_plates" / "images"
OUTPUT_CSV = PROJECT_ROOT / "data" / "pseudo_plates" / "pseudo_labels.csv"
LPRNET_WEIGHTS = INDIAN_LPR_ROOT / "weights" / "best_lprnet.pth"

IMAGE_SIZE = (94, 24)
BATCH_SIZE = 32

PLATE_REGEX = re.compile(r"^[A-Z0-9]{6,12}$")


def clean_text(text):
    text = text.upper()
    text = "".join(ch for ch in text if ch.isalnum())
    return text


def preprocess_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32)
    image -= 127.5
    image *= 0.0078125
    image = np.transpose(image, (2, 0, 1))

    return torch.from_numpy(image)


def is_valid_label(label):
    if not PLATE_REGEX.match(label):
        return False

    if len(label) < 6 or len(label) > 12:
        return False

    return True


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = build_lprnet(
        lpr_max_len=18,
        phase=False,
        class_num=37,
        dropout_rate=0
    )

    state_dict = torch.load(str(LPRNET_WEIGHTS), map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(INPUT_DIR.glob(ext))

    image_paths = sorted(image_paths)

    rows = []

    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start:start + BATCH_SIZE]
        batch_images = []

        valid_paths = []

        for path in batch_paths:
            tensor = preprocess_image(path)

            if tensor is None:
                continue

            batch_images.append(tensor)
            valid_paths.append(path)

        if not batch_images:
            continue

        images_tensor = torch.stack(batch_images, 0).to(device)

        with torch.no_grad():
            predictions = Greedy_Decode_inference(model, images_tensor)

        for path, pred in zip(valid_paths, predictions):
            label = clean_text(pred)

            if is_valid_label(label):
                relative_path = path.relative_to(OUTPUT_CSV.parent)
                rows.append([str(relative_path), label])
                print(f"OK: {path.name} -> {label}")
            else:
                print(f"SKIP: {path.name} -> {label}")

    with open(OUTPUT_CSV, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "text"])
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} pseudo-labels to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()