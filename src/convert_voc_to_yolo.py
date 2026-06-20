from pathlib import Path
import xml.etree.ElementTree as ET
import shutil
import random


RAW_DIR = Path("data/raw_plate")
IMAGES_DIR = RAW_DIR / "images"
ANNOTATIONS_DIR = RAW_DIR / "annotations"

OUTPUT_DIR = Path("data/license_plate")
TRAIN_RATIO = 0.8

CLASS_NAME_TO_ID = {
    "licence": 0,
    "license": 0,
    "license_plate": 0,
    "number_plate": 0
}


def convert_box(size, box):
    img_w, img_h = size
    xmin, ymin, xmax, ymax = box

    x_center = ((xmin + xmax) / 2) / img_w
    y_center = ((ymin + ymax) / 2) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h

    return x_center, y_center, width, height


def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.find("filename").text

    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    yolo_lines = []

    for obj in root.findall("object"):
        class_name = obj.find("name").text.strip().lower()

        if class_name not in CLASS_NAME_TO_ID:
            continue

        class_id = CLASS_NAME_TO_ID[class_name]

        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        x_center, y_center, width, height = convert_box(
            (img_w, img_h),
            (xmin, ymin, xmax, ymax)
        )

        yolo_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )

    return filename, yolo_lines


def prepare_dirs():
    for split in ["train", "valid"]:
        (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)


def main():
    prepare_dirs()

    xml_files = list(ANNOTATIONS_DIR.glob("*.xml"))
    random.shuffle(xml_files)

    split_idx = int(len(xml_files) * TRAIN_RATIO)

    train_files = xml_files[:split_idx]
    valid_files = xml_files[split_idx:]

    for split_name, files in [("train", train_files), ("valid", valid_files)]:
        for xml_path in files:
            filename, yolo_lines = parse_xml(xml_path)

            image_path = IMAGES_DIR / filename

            if not image_path.exists():
                print(f"Missing image: {image_path}")
                continue

            output_image_path = OUTPUT_DIR / split_name / "images" / filename
            output_label_path = OUTPUT_DIR / split_name / "labels" / f"{Path(filename).stem}.txt"

            shutil.copy(image_path, output_image_path)

            with open(output_label_path, "w") as f:
                f.write("\n".join(yolo_lines))

    data_yaml = OUTPUT_DIR / "data.yaml"

    data_yaml.write_text(
        """path: data/license_plate
train: train/images
val: valid/images

names:
  0: license_plate
"""
    )

    print("Conversion complete.")
    print(f"YOLO dataset saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()