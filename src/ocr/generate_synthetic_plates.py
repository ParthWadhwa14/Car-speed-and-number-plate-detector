from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm
import random
import csv
import string


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = Path("data/synthetic_plates")
IMAGE_DIR = OUTPUT_DIR / "images"
CSV_PATH = OUTPUT_DIR / "labels.csv"

DEBUG_DIR = Path("outputs")
DEBUG_GRID_PATH = DEBUG_DIR / "synthetic_debug_grid.jpg"

NUM_IMAGES = 50000

# Generate larger images first, then training code resizes them.
# Larger canvas prevents text clipping.
IMAGE_WIDTH = 240
IMAGE_HEIGHT = 72

TEXT_MARGIN_X = 16
TEXT_MARGIN_Y = 10

STATE_CODES = [
    "DL", "HR", "UP", "RJ", "PB", "MH", "GJ", "KA", "TN", "KL",
    "AP", "TS", "TG", "WB", "BR", "MP", "CH", "UK", "HP", "OD",
    "CG", "GA", "PY", "TR", "SK", "AS", "JH", "JK", "LA", "BH"
]

LETTERS = string.ascii_uppercase
DIGITS = string.digits

RANDOM_SEED = 42


# ============================================================
# TEXT GENERATION
# ============================================================

def generate_plate_text():
    """
    Indian-style synthetic number plate.

    Examples:
    DL05K3705
    KA99G4684
    MH18EC3116
    """
    state = random.choice(STATE_CODES)
    district = f"{random.randint(1, 99):02d}"
    series_len = random.choice([1, 2])
    series = "".join(random.choice(LETTERS) for _ in range(series_len))
    number = f"{random.randint(1, 9999):04d}"

    return f"{state}{district}{series}{number}"


# ============================================================
# FONT HANDLING
# ============================================================

def load_font(size):
    possible_fonts = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    ]

    for font_path in possible_fonts:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size)

    return ImageFont.load_default()


def get_text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return width, height, bbox


def get_fitting_font(draw, text):
    max_text_width = IMAGE_WIDTH - 2 * TEXT_MARGIN_X
    max_text_height = IMAGE_HEIGHT - 2 * TEXT_MARGIN_Y

    for font_size in range(54, 20, -1):
        font = load_font(font_size)
        text_w, text_h, bbox = get_text_size(draw, text, font)

        if text_w <= max_text_width and text_h <= max_text_height:
            return font, bbox

    font = load_font(20)
    _, _, bbox = get_text_size(draw, text, font)
    return font, bbox


# ============================================================
# IMAGE CREATION
# ============================================================

def add_safe_noise(image):
    """
    Mild synthetic variation.
    No destructive augmentation here.
    We avoid cropping, strong rotation, or anything that can remove characters.
    """
    if random.random() < 0.20:
        image = image.filter(
            ImageFilter.GaussianBlur(radius=random.uniform(0.15, 0.35))
        )

    return image


def create_plate_image(text):
    bg_color = random.choice([
        (245, 245, 245),
        (250, 250, 250),
        (255, 255, 255),
        (240, 240, 235),
    ])

    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), bg_color)
    draw = ImageDraw.Draw(image)

    # Outer border
    border_width = random.choice([2, 3])
    draw.rectangle(
        [4, 4, IMAGE_WIDTH - 5, IMAGE_HEIGHT - 5],
        outline=(0, 0, 0),
        width=border_width
    )

    font, bbox = get_fitting_font(draw, text)
    text_w, text_h, bbox = get_text_size(draw, text, font)

    # bbox can have negative offsets depending on font.
    x = (IMAGE_WIDTH - text_w) // 2 - bbox[0]
    y = (IMAGE_HEIGHT - text_h) // 2 - bbox[1]

    # Small safe random movement, but keep text inside margins.
    x += random.randint(-3, 3)
    y += random.randint(-2, 2)

    x = max(TEXT_MARGIN_X, min(x, IMAGE_WIDTH - TEXT_MARGIN_X - text_w))
    y = max(TEXT_MARGIN_Y, min(y, IMAGE_HEIGHT - TEXT_MARGIN_Y - text_h))

    draw.text((x, y), text, fill=(0, 0, 0), font=font)

    image = add_safe_noise(image)

    return image


# ============================================================
# DEBUG GRID
# ============================================================

def save_debug_grid(rows):
    DEBUG_DIR.mkdir(exist_ok=True)

    sample_rows = rows[:16]

    cell_w = 300
    cell_h = 115
    cols = 4
    rows_count = 4

    canvas = Image.new("RGB", (cell_w * cols, cell_h * rows_count), "white")
    draw = ImageDraw.Draw(canvas)

    for i, row in enumerate(sample_rows):
        image_rel_path, label = row
        image_path = OUTPUT_DIR / image_rel_path

        image = Image.open(image_path).convert("RGB")
        image = image.resize((240, 72))

        x = (i % cols) * cell_w
        y = (i // cols) * cell_h

        canvas.paste(image, (x + 10, y + 5))
        draw.text((x + 10, y + 82), label, fill=(0, 0, 0))

    canvas.save(DEBUG_GRID_PATH)
    print(f"Debug grid saved to: {DEBUG_GRID_PATH}")


# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(RANDOM_SEED)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for i in tqdm(range(NUM_IMAGES)):
        text = generate_plate_text()
        image = create_plate_image(text)

        filename = f"synthetic_{i:06d}.png"
        image_path = IMAGE_DIR / filename

        image.save(image_path)

        rows.append([f"images/{filename}", text])

    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "text"])
        writer.writerows(rows)

    save_debug_grid(rows)

    print(f"Saved {NUM_IMAGES} synthetic plates to: {OUTPUT_DIR}")
    print(f"Labels saved to: {CSV_PATH}")


if __name__ == "__main__":
    main()