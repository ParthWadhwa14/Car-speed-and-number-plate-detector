from pathlib import Path
import random
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from train_crnn_synthetic import (
    AttentionOCR,
    CHARS,
    CHAR_TO_IDX,
    IDX_TO_CHAR,
    PAD_IDX,
    SOS_IDX,
    EOS_IDX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_TEXT_LEN,
    OUTPUT_SEQ_LEN,
    NUM_CLASSES,
    get_device,
    levenshtein_distance,
)


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/pseudo_plates")
CSV_PATH = DATA_DIR / "pseudo_labels.csv"
IMAGE_ROOT = DATA_DIR

SYNTHETIC_MODEL_PATH = Path("models/attention_ocr_synthetic_best.pth")

MODEL_DIR = Path("models")
BEST_MODEL_PATH = MODEL_DIR / "attention_ocr_pseudo_finetuned_best.pth"
LAST_MODEL_PATH = MODEL_DIR / "attention_ocr_pseudo_finetuned_last.pth"

TRAIN_RATIO = 0.9

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0

MIN_LABEL_LEN = 7
MAX_LABEL_LEN = 10

USE_STATE_PREFIX_FILTER = True

STATE_CODES = {
    "DL", "HR", "UP", "RJ", "PB", "MH", "GJ", "KA", "TN", "KL",
    "AP", "TS", "TG", "WB", "BR", "MP", "CH", "UK", "HP", "OD",
    "CG", "GA", "PY", "TR", "SK", "AS", "JH", "JK", "LA", "BH"
}


# ============================================================
# UTILS
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def decode_predictions(logits):
    preds = logits.argmax(dim=2)

    decoded_texts = []

    for row in preds:
        text = ""

        for idx in row.tolist():
            if idx == EOS_IDX:
                break

            if idx in [PAD_IDX, SOS_IDX]:
                continue

            text += IDX_TO_CHAR.get(idx, "")

        decoded_texts.append(text)

    return decoded_texts


# ============================================================
# DATASET
# ============================================================

class PseudoPlateDataset(Dataset):
    def __init__(self, dataframe, image_root, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def encode(self, text):
        char_ids = [CHAR_TO_IDX[ch] for ch in text]

        target = char_ids + [EOS_IDX]
        decoder_input = [SOS_IDX] + char_ids

        target = target[:OUTPUT_SEQ_LEN]
        decoder_input = decoder_input[:OUTPUT_SEQ_LEN]

        while len(target) < OUTPUT_SEQ_LEN:
            target.append(PAD_IDX)

        while len(decoder_input) < OUTPUT_SEQ_LEN:
            decoder_input.append(PAD_IDX)

        return (
            torch.tensor(decoder_input, dtype=torch.long),
            torch.tensor(target, dtype=torch.long)
        )

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = self.image_root / row["image_path"]
        text = str(row["text"]).upper().strip()

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        decoder_input, target = self.encode(text)

        return image, decoder_input, target, text


def prepare_data():
    df = pd.read_csv(CSV_PATH)

    df["image_path"] = df["image_path"].astype(str)
    df["text"] = df["text"].astype(str).str.upper().str.strip()

    before = len(df)

    df = df[df["text"].str.fullmatch(r"[A-Z0-9]+")]
    df = df[df["text"].str.len().between(MIN_LABEL_LEN, MAX_LABEL_LEN)]

    def valid_chars(text):
        return all(ch in CHAR_TO_IDX for ch in text)

    df = df[df["text"].apply(valid_chars)]

    if USE_STATE_PREFIX_FILTER:
        df = df[df["text"].str[:2].isin(STATE_CODES)]

    # Ensure image files actually exist
    df = df[df["image_path"].apply(lambda p: (IMAGE_ROOT / p).exists())]

    after = len(df)

    print(f"Pseudo labels before filtering: {before}")
    print(f"Pseudo labels after filtering:  {after}")
    print("Label length distribution:")
    print(df["text"].str.len().value_counts().sort_index())

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    split_idx = int(len(df) * TRAIN_RATIO)

    train_df = df.iloc[:split_idx].reset_index(drop=True)
    valid_df = df.iloc[split_idx:].reset_index(drop=True)

    return train_df, valid_df


def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),

        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.12, contrast=0.12)
        ], p=0.20),

        transforms.RandomApply([
            transforms.RandomAffine(
                degrees=1.5,
                translate=(0.01, 0.02),
                scale=(0.98, 1.02),
                shear=1.0
            )
        ], p=0.20),

        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    valid_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    return train_transform, valid_transform


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, valid_loader, device):
    model.eval()

    exact_correct = 0
    total_samples = 0

    total_edit_distance = 0
    total_normalizer = 0

    sample_predictions = []

    with torch.no_grad():
        for images, decoder_inputs, targets, texts in valid_loader:
            images = images.to(device)

            logits = model(images, decoder_inputs=None)
            preds = decode_predictions(logits.detach().cpu())

            for pred, true_text in zip(preds, texts):
                if pred == true_text:
                    exact_correct += 1

                edit_dist = levenshtein_distance(pred, true_text)

                total_edit_distance += edit_dist
                total_normalizer += max(len(pred), len(true_text), 1)
                total_samples += 1

                if len(sample_predictions) < 12:
                    sample_predictions.append((pred, true_text))

    exact_acc = exact_correct / total_samples if total_samples else 0.0
    char_acc = 1.0 - (total_edit_distance / total_normalizer) if total_normalizer else 0.0
    char_acc = max(0.0, char_acc)

    return exact_acc, char_acc, sample_predictions


# ============================================================
# MAIN
# ============================================================

def main():
    set_seed(42)
    MODEL_DIR.mkdir(exist_ok=True)

    if not SYNTHETIC_MODEL_PATH.exists():
        raise FileNotFoundError(f"Synthetic OCR model not found: {SYNTHETIC_MODEL_PATH}")

    train_df, valid_df = prepare_data()

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(valid_df)}")

    if len(train_df) == 0:
        raise RuntimeError("No training samples left after filtering. Reduce filtering strictness.")

    train_transform, valid_transform = build_transforms()

    train_dataset = PseudoPlateDataset(train_df, IMAGE_ROOT, train_transform)
    valid_dataset = PseudoPlateDataset(valid_df, IMAGE_ROOT, valid_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    device = get_device()
    print(f"Using device: {device}")

    checkpoint = torch.load(SYNTHETIC_MODEL_PATH, map_location="cpu")

    model = AttentionOCR(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_score = -1.0
    printed_shape = False

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for images, decoder_inputs, targets, texts in progress_bar:
            images = images.to(device)
            decoder_inputs = decoder_inputs.to(device)
            targets = targets.to(device)

            logits = model(images, decoder_inputs=decoder_inputs)

            if not printed_shape:
                print(f"\nDebug logits shape: {logits.shape}")
                print(f"Debug decoder input shape: {decoder_inputs.shape}")
                print(f"Debug target shape: {targets.shape}")
                print(f"Debug first target text: {texts[0]}")
                printed_shape = True

            loss = criterion(
                logits.reshape(-1, NUM_CLASSES),
                targets.reshape(-1)
            )

            if torch.isnan(loss):
                raise ValueError("Loss became NaN. Training stopped.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)

        exact_acc, char_acc, samples = evaluate(model, valid_loader, device)

        print(
            f"\nEpoch {epoch}: "
            f"train_loss={avg_loss:.4f}, "
            f"valid_plate_acc={exact_acc:.4f}, "
            f"valid_char_acc={char_acc:.4f}"
        )

        print("Sample predictions:")
        for pred, true_text in samples:
            print(f"  pred: {pred:12s} | pseudo-label: {true_text}")

        torch.save({
            "model_state_dict": model.state_dict(),
            "chars": CHARS,
            "pad_idx": PAD_IDX,
            "sos_idx": SOS_IDX,
            "eos_idx": EOS_IDX,
            "image_height": IMAGE_HEIGHT,
            "image_width": IMAGE_WIDTH,
            "max_text_len": MAX_TEXT_LEN,
            "output_seq_len": OUTPUT_SEQ_LEN,
            "model_type": "cnn_bilstm_attention",
            "trained_on": "synthetic_plus_pseudo_real"
        }, LAST_MODEL_PATH)

        score = exact_acc + 0.1 * char_acc

        if score > best_score:
            best_score = score

            torch.save({
                "model_state_dict": model.state_dict(),
                "chars": CHARS,
                "pad_idx": PAD_IDX,
                "sos_idx": SOS_IDX,
                "eos_idx": EOS_IDX,
                "image_height": IMAGE_HEIGHT,
                "image_width": IMAGE_WIDTH,
                "max_text_len": MAX_TEXT_LEN,
                "output_seq_len": OUTPUT_SEQ_LEN,
                "model_type": "cnn_bilstm_attention",
                "trained_on": "synthetic_plus_pseudo_real"
            }, BEST_MODEL_PATH)

            print(f"Saved best model: {BEST_MODEL_PATH}")

    print("\nFine-tuning complete.")
    print(f"Best fine-tuned model saved to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()