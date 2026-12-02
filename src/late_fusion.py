from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCOS_data_without_infertility.xlsx"
MODEL_DIR = ROOT / "outputs"
ULTRA_DIR = ROOT / "output" / "ultrasound"
RESULT_DIR = ROOT / "output" / "fusion"

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- ULTRASOUND CNN ----------------

class UltrasoundCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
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
        return self.classifier(self.features(x))


def load_best_model(group):
    candidates = []

    for path in MODEL_DIR.glob(f"{group.lower()}_*.joblib"):
        if any(x in path.name for x in [
            "classification", "confusion", "roc"
        ]):
            continue

        try:
            artifact = joblib.load(path)
            if isinstance(artifact, dict) and "pipeline" in artifact:
                metrics = artifact.get("test_metrics", {})
                candidates.append((metrics.get("roc_auc", 0), path, artifact))
        except Exception:
            continue

    if not candidates:
        raise FileNotFoundError(f"No saved {group} models found.")

    _, path, artifact = max(candidates, key=lambda x: x[0])

    print(f"{group} model selected: {path.name}")
    print(f"Stored test ROC-AUC: {artifact['test_metrics']['roc_auc']:.4f}")

    return artifact


# ---------------- LOAD MODELS ----------------

print("\n========== LOADING MODELS ==========")

clinical_model = load_best_model("clinical")
hormonal_model = load_best_model("hormonal")

checkpoint = torch.load(
    ULTRA_DIR / "ultrasound_cnn.pth",
    map_location=DEVICE
)

ultrasound_model = UltrasoundCNN().to(DEVICE)
ultrasound_model.load_state_dict(checkpoint["model_state_dict"])
ultrasound_model.eval()

print("Ultrasound CNN loaded successfully.")


# ---------------- DEMONSTRATION INPUT ----------------

print("\n========== PREPARING DEMO INPUT ==========")

df = pd.read_excel(DATA, sheet_name="Full_new")
df.columns = df.columns.astype(str).str.strip()

target = "PCOS (Y/N)"

# Demonstration only: use one source-dataset row as an example.
# This is not an independent test or validation prediction.
valid_rows = df[pd.to_numeric(df[target], errors="coerce").isin([0, 1])]

if valid_rows.empty:
    raise ValueError("No valid demonstration patient row found.")

sample = valid_rows.iloc[0]

clinical_features = clinical_model["features"]
hormonal_features = hormonal_model["features"]

clinical_input = pd.DataFrame([{
    feature: pd.to_numeric(
        pd.Series([sample.get(feature)]), errors="coerce"
    ).iloc[0]
    for feature in clinical_features
}])

hormonal_input = pd.DataFrame([{
    feature: pd.to_numeric(
        pd.Series([sample.get(feature)]), errors="coerce"
    ).iloc[0]
    for feature in hormonal_features
}])

if clinical_input.isna().all(axis=1).iloc[0]:
    raise ValueError("Clinical demo input is empty.")

if hormonal_input.isna().all(axis=1).iloc[0]:
    raise ValueError("Hormonal demo input is empty.")


# ---------------- CLINICAL + HORMONAL PREDICTIONS ----------------

print("\n========== TABULAR PREDICTIONS ==========")

clinical_pipeline = clinical_model["pipeline"]
hormonal_pipeline = hormonal_model["pipeline"]


def positive_probability(model, data):
    probabilities = model.predict_proba(data)[0]
    classes = list(model.classes_)
    return float(probabilities[classes.index(1)])


clinical_probability = positive_probability(
    clinical_pipeline, clinical_input
)

hormonal_probability = positive_probability(
    hormonal_pipeline, hormonal_input
)

# Equal-weight prototype late fusion.
# This score is illustrative and not clinically calibrated.
fused_probability = (
    clinical_probability + hormonal_probability
) / 2

print(f"Clinical PCOS probability:  {clinical_probability:.4f}")
print(f"Hormonal PCOS probability:  {hormonal_probability:.4f}")
print(f"Combined prototype score:   {fused_probability:.4f}")


# ---------------- ULTRASOUND PREDICTION ----------------

print("\n========== ULTRASOUND PREDICTION ==========")

image_dir = (
    ROOT / "data" / "ultrasound" /
    "updated train dataset" / "images"
)

images = sorted(image_dir.glob("*.jpg"))

if not images:
    images = sorted(image_dir.glob("*.JPG"))

if not images:
    raise FileNotFoundError("No ultrasound demonstration image found.")

demo_image = images[0]

image = Image.open(demo_image).convert("L")
image = image.resize(
    (IMAGE_SIZE, IMAGE_SIZE),
    Image.Resampling.BILINEAR
)

array = np.asarray(image, dtype=np.float32) / 255.0
tensor = torch.tensor(array).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    output = ultrasound_model(tensor)
    probabilities = torch.softmax(output, dim=1)[0]

pco_probability = float(probabilities[1])
pco_prediction = (
    "Visible" if pco_probability >= 0.5 else "Not-visible"
)

print("Demonstration image:", demo_image.name)
print(f"PCO visibility probability: {pco_probability:.4f}")
print("Ultrasound finding:", pco_prediction)


# ---------------- FINAL DECISION SUPPORT SUMMARY ----------------

if fused_probability >= 0.5:
    tabular_result = "PCOS-positive model prediction"
else:
    tabular_result = "PCOS-negative model prediction"

if clinical_probability >= hormonal_probability:
    stronger_branch = "Clinical"
else:
    stronger_branch = "Hormonal"

result = {
    "project": "AI-Based PCOS Prediction and Phenotype Classification System",
    "mode": "Illustrative demonstration only",
    "clinical_model": clinical_model["test_metrics"],
    "hormonal_model": hormonal_model["test_metrics"],
    "clinical_pcos_probability": clinical_probability,
    "hormonal_pcos_probability": hormonal_probability,
    "clinical_hormonal_prototype_score": fused_probability,
    "clinical_hormonal_model_output": tabular_result,
    "stronger_tabular_probability": stronger_branch,
    "ultrasound_image": demo_image.name,
    "ultrasound_pco_visibility_probability": pco_probability,
    "ultrasound_finding": pco_prediction,
    "limitations": [
        "Clinical and hormonal branches use the same source dataset and split settings.",
        "The ultrasound dataset has no verified patient-level linkage to the tabular dataset.",
        "The ultrasound finding is not itself a PCOS diagnosis.",
        "The equal-weight clinical-hormonal score is an illustrative prototype, not a calibrated or independently validated fusion model.",
        "The demonstration uses a source-dataset row and an independently selected ultrasound image."
    ]
}

with open(RESULT_DIR / "fusion_demo_results.json", "w") as f:
    json.dump(result, f, indent=4)

with open(RESULT_DIR / "fusion_explanation.txt", "w") as f:
    f.write("PCOS MULTIMODAL DECISION-SUPPORT DEMONSTRATION\n")
    f.write("=" * 48 + "\n\n")
    f.write(f"Clinical probability: {clinical_probability:.4f}\n")
    f.write(f"Hormonal probability: {hormonal_probability:.4f}\n")
    f.write(f"Clinical-hormonal prototype score: {fused_probability:.4f}\n")
    f.write(f"Tabular model output: {tabular_result}\n\n")
    f.write(f"Ultrasound finding: PCO {pco_prediction}\n")
    f.write(f"PCO visibility probability: {pco_probability:.4f}\n\n")
    f.write("EXPLANATION:\n")
    f.write(
        "The tabular prototype score is the equal-weight average "
        "of clinical and hormonal PCOS probabilities.\n"
    )
    f.write(
        "The ultrasound CNN independently estimates whether PCO "
        "is visible in the supplied image.\n\n"
    )
    f.write(
        "IMPORTANT: The ultrasound image is not verified to belong "
        "to the tabular demonstration patient. These outputs must "
        "not be interpreted as a clinically validated multimodal "
        "PCOS diagnosis.\n"
    )

print("\n========== FINAL DEMONSTRATION ==========")
print("Tabular result:", tabular_result)
print("Ultrasound finding:", pco_prediction)
print("\nSaved:")
print(RESULT_DIR / "fusion_demo_results.json")
print(RESULT_DIR / "fusion_explanation.txt")
print("\nDemonstration completed.")
