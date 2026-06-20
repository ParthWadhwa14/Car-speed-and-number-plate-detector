from pathlib import Path
import cv2

from easyocr_plate_reader import read_plate_easyocr


IMAGE_PATH = Path("data/test_images/00000000.jpg")
OUTPUT_DIR = Path("outputs/easyocr_test")


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    text, confidence = read_plate_easyocr(
        image,
        debug_dir=OUTPUT_DIR,
        prefix="test"
    )

    print(f"Predicted plate: {text}")
    print(f"Confidence: {confidence:.3f}")
    print(f"Debug crops saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()