from pathlib import Path
import hashlib
import json
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ultrasound" / "updated train dataset"
IMAGE_DIR = DATA_DIR / "images"
LABEL_FILE = DATA_DIR / "class_label.xlsx"
OUTPUT_DIR = ROOT / "output" / "ultrasound"

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 8
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device("cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- LOAD AND CLEAN LABELS ----------------

print("\n========== ULTRASOUND CNN ==========")

if not LABEL_FILE.exists():
    raise FileNotFoundError(f"Label file not found: {LABEL_FILE}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

df = pd.read_excel(LABEL_FILE)

image_col = df.columns[0]
pco_col = df.columns[2]

df = df[[image_col, pco_col]].copy()
df.columns = ["image_name", "label"]

df = df.dropna(subset=["image_name", "label"])
df["image_name"] = df["image_name"].astype(str).apply(
    lambda x: Path(x).name
)
df["label"] = df["label"].astype(str).str.strip().str.lower()

label_map = {
    "not-visible": 0,
    "not visible": 0,
    "visible": 1
}

df["target"] = df["label"].map(label_map)
df = df.dropna(subset=["target"]).copy()
df["target"] = df["target"].astype(int)

df["image_path"] = df["image_name"].apply(
    lambda name: IMAGE_DIR / name
)

df = df[df["image_path"].apply(lambda p: p.exists())].copy()

print("Images with valid labels:", len(df))


# ---------------- DUPLICATE IMAGE AUDIT ----------------

print("\nChecking duplicate image contents...")

hashes = []

for path in df["image_path"]:
    with open(path, "rb") as f:
        hashes.append(hashlib.sha256(f.read()).hexdigest())

df["image_hash"] = hashes

# Exclude identical images carrying conflicting labels.
label_counts = df.groupby("image_hash")["target"].nunique()
conflicting_hashes = set(label_counts[label_counts > 1].index)

conflict_count = len(conflicting_hashes)

df = df[~df["image_hash"].isin(conflicting_hashes)].copy()

# Keep only one copy of each identical image.
df = df.drop_duplicates(subset="image_hash").copy()

print("Conflicting duplicate groups excluded:", conflict_count)
print("Unique usable images:", len(df))
print("\nClass distribution:")
print(df["target"].value_counts().sort_index())

if df["target"].nunique() != 2:
    raise ValueError("Both PCO visibility classes are required.")

if df["target"].value_counts().min() < 2:
    raise ValueError("Not enough images in one class for train/test split.")


# ---------------- TRAIN / TEST SPLIT ----------------

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=df["target"]
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nTraining images:", len(train_df))
print("Testing images:", len(test_df))


# ---------------- IMAGE DATASET ----------------

class UltrasoundDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image = Image.open(row["image_path"]).convert("L")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.expand_dims(array, axis=0)

        image_tensor = torch.tensor(array, dtype=torch.float32)
        label_tensor = torch.tensor(
            int(row["target"]), dtype=torch.long
        )

        return image_tensor, label_tensor


train_loader = DataLoader(
    UltrasoundDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    UltrasoundDataset(test_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- CNN ARCHITECTURE ----------------

class UltrasoundCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = UltrasoundCNN().to(DEVICE)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_df["target"].to_numpy()
)

weights_tensor = torch.tensor(
    class_weights, dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)


# ---------------- TRAINING ----------------

print("\n========== TRAINING CNN ==========")

history = {
    "train_loss": [],
    "train_accuracy": []
}

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    history["train_loss"].append(epoch_loss)
    history["train_accuracy"].append(epoch_accuracy)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {epoch_loss:.4f} | "
        f"Accuracy: {epoch_accuracy:.4f}"
    )


# ---------------- EVALUATION ----------------

print("\n========== MODEL EVALUATION ==========")

model.eval()

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.numpy().tolist())
        all_probabilities.extend(
            probabilities[:, 1].numpy().tolist()
        )

y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, zero_division=0
)
recall = recall_score(
    y_true, y_pred, zero_division=0
)
f1 = f1_score(
    y_true, y_pred, zero_division=0
)
auc = roc_auc_score(y_true, y_prob)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Not-visible", "Visible"],
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

print("Confusion Matrix:\n", cm)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {auc:.4f}")


# ---------------- SAVE RESULTS ----------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "image_size": IMAGE_SIZE,
        "class_names": ["Not-visible", "Visible"]
    },
    OUTPUT_DIR / "ultrasound_cnn.pth"
)

metrics = {
    "task": "Ultrasound PCO visibility classification",
    "architecture": "Custom CNN",
    "image_size": IMAGE_SIZE,
    "epochs": EPOCHS,
    "training_images": len(train_df),
    "testing_images": len(test_df),
    "conflicting_duplicate_groups_excluded": conflict_count,
    "accuracy": float(accuracy),
    "precision_visible": float(precision),
    "recall_visible": float(recall),
    "f1_visible": float(f1),
    "roc_auc": float(auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": report,
    "class_mapping": {
        "0": "Not-visible",
        "1": "Visible"
    }
}

with open(OUTPUT_DIR / "ultrasound_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame(
    history
).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

plt.figure()
plt.plot(history["train_loss"], label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Ultrasound CNN Training Loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_loss.png")
plt.close()

plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Ultrasound CNN Confusion Matrix")
plt.xticks([0, 1], ["Not-visible", "Visible"])
plt.yticks([0, 1], ["Not-visible", "Visible"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
plt.close()

print("\n========== SAVED OUTPUTS ==========")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nUltrasound CNN training and evaluation completed.")
