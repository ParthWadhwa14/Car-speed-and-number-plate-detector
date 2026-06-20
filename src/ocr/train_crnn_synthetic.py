# from pathlib import Path
# import random
# import pandas as pd
# from PIL import Image

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from torchvision import transforms
# from tqdm import tqdm


# # ============================================================
# # CONFIG
# # ============================================================

# DATA_DIR = Path("data/synthetic_plates")
# CSV_PATH = DATA_DIR / "labels.csv"
# IMAGE_ROOT = DATA_DIR

# MODEL_DIR = Path("models")
# BEST_MODEL_PATH = MODEL_DIR / "crnn_ocr_synthetic_best.pth"
# LAST_MODEL_PATH = MODEL_DIR / "crnn_ocr_synthetic_last.pth"

# IMAGE_HEIGHT = 32
# IMAGE_WIDTH = 160

# # IMPORTANT:
# # First run with "overfit".
# # If overfit works, change to "full".
# RUN_MODE = "overfit"   # "overfit" or "full"

# OVERFIT_SAMPLES = 256

# if RUN_MODE == "overfit":
#     BATCH_SIZE = 32
#     EPOCHS = 40
#     LEARNING_RATE = 1e-4
# else:
#     BATCH_SIZE = 64
#     EPOCHS = 30
#     LEARNING_RATE = 3e-4

# WEIGHT_DECAY = 1e-4
# TRAIN_RATIO = 0.9
# NUM_WORKERS = 0

# CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# BLANK_IDX = 0

# CHAR_TO_IDX = {char: idx + 1 for idx, char in enumerate(CHARS)}
# IDX_TO_CHAR = {idx + 1: char for idx, char in enumerate(CHARS)}
# IDX_TO_CHAR[BLANK_IDX] = ""


# # ============================================================
# # UTILS
# # ============================================================

# def set_seed(seed=42):
#     random.seed(seed)
#     torch.manual_seed(seed)


# def get_device():
#     if torch.backends.mps.is_available():
#         return torch.device("mps")
#     return torch.device("cpu")


# def levenshtein_distance(a, b):
#     dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

#     for i in range(len(a) + 1):
#         dp[i][0] = i

#     for j in range(len(b) + 1):
#         dp[0][j] = j

#     for i in range(1, len(a) + 1):
#         for j in range(1, len(b) + 1):
#             cost = 0 if a[i - 1] == b[j - 1] else 1
#             dp[i][j] = min(
#                 dp[i - 1][j] + 1,
#                 dp[i][j - 1] + 1,
#                 dp[i - 1][j - 1] + cost
#             )

#     return dp[len(a)][len(b)]


# # ============================================================
# # DATASET
# # ============================================================

# class PlateDataset(Dataset):
#     def __init__(self, dataframe, image_root, transform=None):
#         self.df = dataframe.reset_index(drop=True)
#         self.image_root = Path(image_root)
#         self.transform = transform

#     def __len__(self):
#         return len(self.df)

#     def encode_text(self, text):
#         return torch.tensor(
#             [CHAR_TO_IDX[ch] for ch in text],
#             dtype=torch.long
#         )

#     def __getitem__(self, idx):
#         row = self.df.iloc[idx]

#         image_path = self.image_root / row["image_path"]
#         text = str(row["text"]).upper().strip()

#         image = Image.open(image_path).convert("RGB")

#         if self.transform:
#             image = self.transform(image)

#         label = self.encode_text(text)

#         return image, label, text


# def collate_fn(batch):
#     images, labels, texts = zip(*batch)

#     images = torch.stack(images, 0)

#     label_lengths = torch.tensor(
#         [len(label) for label in labels],
#         dtype=torch.long
#     )

#     labels = torch.cat(labels)

#     return images, labels, label_lengths, texts


# def prepare_data():
#     df = pd.read_csv(CSV_PATH)
#     df["text"] = df["text"].astype(str).str.upper().str.strip()

#     df = df[df["text"].str.len().between(6, 10)]
#     df = df[df["text"].str.fullmatch(r"[A-Z0-9]+")]

#     def valid_chars(text):
#         return all(ch in CHAR_TO_IDX for ch in text)

#     df = df[df["text"].apply(valid_chars)]
#     df = df.sample(frac=1, random_state=42).reset_index(drop=True)

#     if RUN_MODE == "overfit":
#         small_df = df.iloc[:OVERFIT_SAMPLES].reset_index(drop=True)

#         # Same data for train and validation.
#         # This is intentional: the model should be able to memorize it.
#         return small_df, small_df

#     split_idx = int(len(df) * TRAIN_RATIO)

#     train_df = df.iloc[:split_idx].reset_index(drop=True)
#     valid_df = df.iloc[split_idx:].reset_index(drop=True)

#     return train_df, valid_df


# def build_transforms():
#     clean_transform = transforms.Compose([
#         transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5])
#     ])

#     if RUN_MODE == "overfit":
#         return clean_transform, clean_transform

#     train_transform = transforms.Compose([
#         transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
#         transforms.Grayscale(num_output_channels=1),

#         transforms.RandomApply([
#             transforms.ColorJitter(brightness=0.15, contrast=0.15)
#         ], p=0.25),

#         transforms.RandomApply([
#             transforms.RandomAffine(
#                 degrees=2,
#                 translate=(0.015, 0.03),
#                 scale=(0.97, 1.03),
#                 shear=1.5
#             )
#         ], p=0.25),

#         transforms.RandomApply([
#             transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.4))
#         ], p=0.10),

#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5])
#     ])

#     return train_transform, clean_transform


# # ============================================================
# # MODEL
# # ============================================================

# class CRNN(nn.Module):
#     """
#     Input:
#         B x 1 x 32 x 160

#     CNN output:
#         B x 256 x 1 x 40

#     Sequence:
#         40 x B x 256

#     Final output:
#         40 x B x num_classes
#     """

#     def __init__(self, num_classes):
#         super().__init__()

#         self.cnn = nn.Sequential(
#             # 1 x 32 x 160 -> 64 x 16 x 80
#             nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),

#             # 64 x 16 x 80 -> 128 x 8 x 40
#             nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2),

#             # 128 x 8 x 40 -> 256 x 8 x 40
#             nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),

#             # 256 x 8 x 40 -> 256 x 4 x 40
#             nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

#             # 256 x 4 x 40 -> 256 x 4 x 40
#             nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),

#             # 256 x 4 x 40 -> 256 x 2 x 40
#             nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

#             # 256 x 2 x 40 -> 256 x 1 x 40
#             nn.Conv2d(256, 256, kernel_size=(2, 1), stride=1, padding=0),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),
#         )

#         self.rnn = nn.LSTM(
#             input_size=256,
#             hidden_size=128,
#             num_layers=2,
#             bidirectional=True,
#             batch_first=False,
#             dropout=0.20
#         )

#         self.classifier = nn.Linear(256, num_classes)

#         # Reduce early CTC collapse into blank.
#         with torch.no_grad():
#             self.classifier.bias[BLANK_IDX] = -2.0

#     def forward(self, x):
#         features = self.cnn(x)

#         if features.size(2) != 1:
#             raise ValueError(f"Expected feature height = 1, got {features.shape}")

#         features = features.squeeze(2)        # B x C x W
#         features = features.permute(2, 0, 1)  # W x B x C

#         recurrent, _ = self.rnn(features)
#         logits = self.classifier(recurrent)

#         return logits


# # ============================================================
# # DECODING / EVALUATION
# # ============================================================

# def decode_predictions(logits):
#     """
#     logits: T x B x C
#     """
#     preds = logits.argmax(2)       # T x B
#     preds = preds.permute(1, 0)    # B x T

#     decoded = []

#     for pred in preds:
#         text = ""
#         prev = BLANK_IDX

#         for idx in pred.tolist():
#             if idx != BLANK_IDX and idx != prev:
#                 text += IDX_TO_CHAR.get(idx, "")
#             prev = idx

#         decoded.append(text)

#     return decoded


# def evaluate(model, valid_loader, device):
#     model.eval()

#     exact_correct = 0
#     total_samples = 0

#     total_edit_distance = 0
#     total_chars = 0

#     sample_predictions = []

#     with torch.no_grad():
#         for images, labels, label_lengths, texts in valid_loader:
#             images = images.to(device)

#             logits = model(images).detach().cpu()
#             preds = decode_predictions(logits)

#             for pred, true_text in zip(preds, texts):
#                 if pred == true_text:
#                     exact_correct += 1

#                 total_edit_distance += levenshtein_distance(pred, true_text)
#                 total_chars += len(true_text)
#                 total_samples += 1

#                 if len(sample_predictions) < 10:
#                     sample_predictions.append((pred, true_text))

#     exact_acc = exact_correct / total_samples if total_samples else 0
#     char_acc = 1 - (total_edit_distance / total_chars) if total_chars else 0
#     char_acc = max(0.0, char_acc)

#     return exact_acc, char_acc, sample_predictions


# # ============================================================
# # TRAINING
# # ============================================================

# def main():
#     set_seed(42)
#     MODEL_DIR.mkdir(exist_ok=True)

#     train_df, valid_df = prepare_data()

#     print(f"RUN_MODE: {RUN_MODE}")
#     print(f"Training samples: {len(train_df)}")
#     print(f"Validation samples: {len(valid_df)}")

#     train_transform, valid_transform = build_transforms()

#     train_dataset = PlateDataset(train_df, IMAGE_ROOT, train_transform)
#     valid_dataset = PlateDataset(valid_df, IMAGE_ROOT, valid_transform)

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=True,
#         num_workers=NUM_WORKERS,
#         collate_fn=collate_fn
#     )

#     valid_loader = DataLoader(
#         valid_dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=False,
#         num_workers=NUM_WORKERS,
#         collate_fn=collate_fn
#     )

#     device = get_device()
#     print(f"Using device: {device}")

#     model = CRNN(num_classes=len(CHARS) + 1).to(device)

#     criterion = nn.CTCLoss(
#         blank=BLANK_IDX,
#         reduction="mean",
#         zero_infinity=True
#     )

#     optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=LEARNING_RATE,
#         weight_decay=WEIGHT_DECAY
#     )

#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode="max",
#         factor=0.5,
#         patience=3
#     )

#     best_char_acc = -1.0
#     printed_shape = False

#     for epoch in range(1, EPOCHS + 1):
#         model.train()
#         total_loss = 0.0

#         progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

#         for images, labels, label_lengths, texts in progress_bar:
#             images = images.to(device)

#             logits = model(images)             # T x B x C
#             log_probs = logits.log_softmax(2)

#             if not printed_shape:
#                 print(f"\nDebug logits shape: {logits.shape}")
#                 print(f"Debug first target: {texts[0]}")
#                 print(f"Debug max label length: {label_lengths.max().item()}")
#                 printed_shape = True

#             batch_size = images.size(0)

#             input_lengths = torch.full(
#                 size=(batch_size,),
#                 fill_value=logits.size(0),
#                 dtype=torch.long
#             )

#             if input_lengths.min().item() < label_lengths.max().item():
#                 raise ValueError(
#                     f"CTC error: input length {input_lengths.min().item()} "
#                     f"is smaller than target length {label_lengths.max().item()}"
#                 )

#             # MPS does not support CTCLoss directly.
#             # Model forward/backward still uses MPS, but CTCLoss is computed on CPU.
#             loss = criterion(
#                 log_probs.cpu(),
#                 labels.cpu(),
#                 input_lengths.cpu(),
#                 label_lengths.cpu()
#             )

#             if torch.isnan(loss):
#                 raise ValueError("Loss became NaN. Training stopped.")

#             optimizer.zero_grad(set_to_none=True)
#             loss.backward()

#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
#             optimizer.step()

#             total_loss += loss.item()
#             progress_bar.set_postfix(loss=f"{loss.item():.4f}")

#         avg_loss = total_loss / len(train_loader)

#         exact_acc, char_acc, samples = evaluate(model, valid_loader, device)
#         scheduler.step(char_acc)

#         current_lr = optimizer.param_groups[0]["lr"]

#         print(
#             f"\nEpoch {epoch}: "
#             f"train_loss={avg_loss:.4f}, "
#             f"valid_plate_acc={exact_acc:.4f}, "
#             f"valid_char_acc={char_acc:.4f}, "
#             f"lr={current_lr:.6f}"
#         )

#         print("Sample predictions:")
#         for pred, true_text in samples:
#             print(f"  pred: {pred:12s} | true: {true_text}")

#         torch.save({
#             "model_state_dict": model.state_dict(),
#             "chars": CHARS,
#             "blank_idx": BLANK_IDX,
#             "image_height": IMAGE_HEIGHT,
#             "image_width": IMAGE_WIDTH,
#             "run_mode": RUN_MODE
#         }, LAST_MODEL_PATH)

#         if char_acc > best_char_acc:
#             best_char_acc = char_acc

#             torch.save({
#                 "model_state_dict": model.state_dict(),
#                 "chars": CHARS,
#                 "blank_idx": BLANK_IDX,
#                 "image_height": IMAGE_HEIGHT,
#                 "image_width": IMAGE_WIDTH,
#                 "run_mode": RUN_MODE
#             }, BEST_MODEL_PATH)

#             print(f"Saved best model: {BEST_MODEL_PATH}")

#         if RUN_MODE == "overfit" and exact_acc >= 0.95:
#             print("Overfit sanity check passed. You can now switch RUN_MODE to 'full'.")
#             break

#     print(f"\nTraining complete. Best validation character accuracy: {best_char_acc:.4f}")


# if __name__ == "__main__":
#     main()




from pathlib import Path
import random
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/synthetic_plates")
CSV_PATH = DATA_DIR / "labels.csv"
IMAGE_ROOT = DATA_DIR

MODEL_DIR = Path("models")
BEST_MODEL_PATH = MODEL_DIR / "attention_ocr_synthetic_best.pth"
LAST_MODEL_PATH = MODEL_DIR / "attention_ocr_synthetic_last.pth"

OUTPUT_DIR = Path("outputs")
DEBUG_GRID_PATH = OUTPUT_DIR / "ocr_debug_grid.jpg"

IMAGE_HEIGHT = 32
IMAGE_WIDTH = 160

# First run overfit. If it works, change to full.
RUN_MODE = "full"  # "overfit" or "full"

OVERFIT_SAMPLES = 256
TRAIN_RATIO = 0.9

MAX_TEXT_LEN = 10
OUTPUT_SEQ_LEN = MAX_TEXT_LEN + 1  # characters + EOS

if RUN_MODE == "overfit":
    BATCH_SIZE = 32
    EPOCHS = 80
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 0.0
else:
    BATCH_SIZE = 64
    EPOCHS = 30
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2

CHAR_TO_IDX = {char: idx + 3 for idx, char in enumerate(CHARS)}
IDX_TO_CHAR = {idx + 3: char for idx, char in enumerate(CHARS)}

NUM_CLASSES = len(CHARS) + 3


# ============================================================
# UTILS
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def levenshtein_distance(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]

    for i in range(len(a) + 1):
        dp[i][0] = i

    for j in range(len(b) + 1):
        dp[0][j] = j

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[len(a)][len(b)]


def save_debug_grid(df):
    OUTPUT_DIR.mkdir(exist_ok=True)

    cell_w = 230
    cell_h = 85
    cols = 4
    rows = 4

    canvas = Image.new("RGB", (cell_w * cols, cell_h * rows), "white")
    draw = ImageDraw.Draw(canvas)

    sample_df = df.iloc[:16].reset_index(drop=True)

    for i, row in sample_df.iterrows():
        image_path = IMAGE_ROOT / row["image_path"]
        label = str(row["text"])

        image = Image.open(image_path).convert("RGB")
        image = image.resize((160, 48))

        x = (i % cols) * cell_w
        y = (i // cols) * cell_h

        canvas.paste(image, (x + 10, y + 5))
        draw.text((x + 10, y + 58), label, fill=(0, 0, 0))

    canvas.save(DEBUG_GRID_PATH)
    print(f"Debug grid saved to: {DEBUG_GRID_PATH}")
    print("Open this image and confirm that each plate image matches the printed label.")


# ============================================================
# DATASET
# ============================================================

class PlateDataset(Dataset):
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
    df["text"] = df["text"].astype(str).str.upper().str.strip()

    df = df[df["text"].str.len().between(6, MAX_TEXT_LEN)]
    df = df[df["text"].str.fullmatch(r"[A-Z0-9]+")]

    def valid_chars(text):
        return all(ch in CHAR_TO_IDX for ch in text)

    df = df[df["text"].apply(valid_chars)]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if RUN_MODE == "overfit":
        small_df = df.iloc[:OVERFIT_SAMPLES].reset_index(drop=True)
        return small_df, small_df

    split_idx = int(len(df) * TRAIN_RATIO)

    train_df = df.iloc[:split_idx].reset_index(drop=True)
    valid_df = df.iloc[split_idx:].reset_index(drop=True)

    return train_df, valid_df


def build_transforms():
    clean_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    if RUN_MODE == "overfit":
        return clean_transform, clean_transform

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.Grayscale(num_output_channels=1),

        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.15, contrast=0.15)
        ], p=0.25),

        transforms.RandomApply([
            transforms.RandomAffine(
                degrees=2,
                translate=(0.015, 0.03),
                scale=(0.97, 1.03),
                shear=1.5
            )
        ], p=0.25),

        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.4))
        ], p=0.10),

        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    return train_transform, clean_transform


# ============================================================
# MODEL
# ============================================================

class AttentionOCR(nn.Module):
    def __init__(
        self,
        num_classes,
        encoder_hidden_size=256,
        decoder_hidden_size=256,
        embedding_dim=128,
        attention_dim=256
    ):
        super().__init__()

        self.num_classes = num_classes
        self.decoder_hidden_size = decoder_hidden_size

        self.cnn = nn.Sequential(
            # 1 x 32 x 160 -> 64 x 16 x 80
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 64 x 16 x 80 -> 128 x 8 x 40
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 128 x 8 x 40 -> 256 x 8 x 40
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # 256 x 8 x 40 -> 256 x 4 x 40
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # 256 x 4 x 40 -> 256 x 2 x 40
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # 256 x 2 x 40 -> 256 x 1 x 40
            nn.Conv2d(256, 256, kernel_size=(2, 1), stride=1, padding=0),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.encoder_rnn = nn.LSTM(
            input_size=256,
            hidden_size=encoder_hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.25
        )

        encoder_output_dim = encoder_hidden_size * 2

        self.embedding = nn.Embedding(
            num_embeddings=num_classes,
            embedding_dim=embedding_dim,
            padding_idx=PAD_IDX
        )

        self.encoder_attention = nn.Linear(encoder_output_dim, attention_dim)
        self.decoder_attention = nn.Linear(decoder_hidden_size, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)

        self.decoder_cell = nn.LSTMCell(
            input_size=embedding_dim + encoder_output_dim,
            hidden_size=decoder_hidden_size
        )

        self.init_hidden = nn.Linear(encoder_output_dim, decoder_hidden_size)
        self.init_cell = nn.Linear(encoder_output_dim, decoder_hidden_size)

        self.classifier = nn.Linear(
            decoder_hidden_size + encoder_output_dim,
            num_classes
        )

    def encode_image(self, images):
        features = self.cnn(images)

        if features.size(2) != 1:
            raise ValueError(f"Expected CNN feature height = 1, got {features.shape}")

        features = features.squeeze(2)          # B x C x W
        features = features.permute(0, 2, 1)    # B x W x C

        encoder_outputs, _ = self.encoder_rnn(features)

        return encoder_outputs                  # B x W x encoder_dim

    def compute_attention(self, encoder_outputs, hidden, encoder_proj):
        decoder_proj = self.decoder_attention(hidden).unsqueeze(1)

        energy = torch.tanh(encoder_proj + decoder_proj)
        scores = self.attention_score(energy).squeeze(-1)

        attention_weights = torch.softmax(scores, dim=1)

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context

    def forward(self, images, decoder_inputs=None):
        encoder_outputs = self.encode_image(images)

        batch_size = images.size(0)
        device = images.device

        encoder_mean = encoder_outputs.mean(dim=1)

        hidden = torch.tanh(self.init_hidden(encoder_mean))
        cell = torch.tanh(self.init_cell(encoder_mean))

        encoder_proj = self.encoder_attention(encoder_outputs)

        outputs = []

        prev_tokens = torch.full(
            size=(batch_size,),
            fill_value=SOS_IDX,
            dtype=torch.long,
            device=device
        )

        for t in range(OUTPUT_SEQ_LEN):
            if decoder_inputs is not None:
                prev_tokens = decoder_inputs[:, t]

            embedded = self.embedding(prev_tokens)

            context = self.compute_attention(
                encoder_outputs,
                hidden,
                encoder_proj
            )

            decoder_input = torch.cat([embedded, context], dim=1)

            hidden, cell = self.decoder_cell(decoder_input, (hidden, cell))

            logits = self.classifier(torch.cat([hidden, context], dim=1))

            outputs.append(logits.unsqueeze(1))

            if decoder_inputs is None:
                prev_tokens = logits.argmax(dim=1)

        outputs = torch.cat(outputs, dim=1)

        return outputs


# ============================================================
# DECODING / EVALUATION
# ============================================================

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

                if len(sample_predictions) < 10:
                    sample_predictions.append((pred, true_text))

    exact_acc = exact_correct / total_samples if total_samples else 0.0
    char_acc = 1.0 - (total_edit_distance / total_normalizer) if total_normalizer else 0.0
    char_acc = max(0.0, char_acc)

    return exact_acc, char_acc, sample_predictions


# ============================================================
# TRAINING
# ============================================================

def main():
    set_seed(42)
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_df, valid_df = prepare_data()

    print(f"RUN_MODE: {RUN_MODE}")
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(valid_df)}")

    save_debug_grid(train_df)

    train_transform, valid_transform = build_transforms()

    train_dataset = PlateDataset(train_df, IMAGE_ROOT, train_transform)
    valid_dataset = PlateDataset(valid_df, IMAGE_ROOT, valid_transform)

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

    model = AttentionOCR(num_classes=NUM_CLASSES).to(device)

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
            print(f"  pred: {pred:12s} | true: {true_text}")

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
            "run_mode": RUN_MODE,
            "model_type": "cnn_bilstm_attention"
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
                "run_mode": RUN_MODE,
                "model_type": "cnn_bilstm_attention"
            }, BEST_MODEL_PATH)

            print(f"Saved best model: {BEST_MODEL_PATH}")

        if RUN_MODE == "overfit" and exact_acc >= 0.95:
            print("Overfit sanity check passed. You can now switch RUN_MODE to 'full'.")
            break

    print("\nTraining complete.")


if __name__ == "__main__":
    main()