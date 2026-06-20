from pathlib import Path
from PIL import Image

import torch
from torchvision import transforms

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


MODEL_PATH = Path("models/attention_ocr_synthetic_best.pth")

# Change this path to any cropped plate image
IMAGE_PATH = Path("data/synthetic_plates/images/synthetic_000000.png")


def decode_prediction(logits):
    preds = logits.argmax(dim=2)[0]

    text = ""

    for idx in preds.tolist():
        if idx == EOS_IDX:
            break

        if idx in [PAD_IDX, SOS_IDX]:
            continue

        text += IDX_TO_CHAR.get(idx, "")

    return text


def main():
    device = get_device()
    print(f"Using device: {device}")

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    model = AttentionOCR(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    image = Image.open(IMAGE_PATH).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_tensor, decoder_inputs=None)

    predicted_text = decode_prediction(logits.cpu())

    print(f"Image: {IMAGE_PATH}")
    print(f"Predicted plate: {predicted_text}")


if __name__ == "__main__":
    main()