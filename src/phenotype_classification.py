from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "PCOS_with_phenotypes.csv"
OUTPUT_DIR = ROOT / "output" / "phenotype"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== PCOS PHENOTYPE CLASSIFICATION ==========")

# 1. LOAD DATA
df = pd.read_csv(DATA_FILE)
df.columns = df.columns.str.strip()

df["Phenotype"] = pd.to_numeric(df["Phenotype"], errors="coerce")

# Keep only PCOS phenotype labels 1, 2, 3 and 4
df = df[df["Phenotype"].isin([1, 2, 3, 4])].copy()
df["Phenotype"] = df["Phenotype"].astype(int)

print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df["Phenotype"].value_counts().sort_index())

# 2. REMOVE TARGET AND DIRECT LEAKAGE COLUMNS
excluded = ["Phenotype", "PCOS_YN", "O_flag", "H_flag", "P_flag"]
excluded = [c for c in excluded if c in df.columns]

X = df.drop(columns=excluded)
y = df["Phenotype"]

X = X.dropna(axis=1, how="all")

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

print("\nExcluded columns:", excluded)
print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

if y.value_counts().min() < 5:
    raise ValueError("Not enough samples for stratified 5-fold cross-validation.")

# 3. PREPROCESSING
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 4. MODELS
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42
    ),
    "SVM": SVC(
        kernel="rbf",
        class_weight="balanced"
    )
}

# 5. STRATIFIED 5-FOLD CROSS-VALIDATION
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}
predictions_by_model = {}
best_model_name = None
best_f1 = -1

for name, classifier in models.items():

    print(f"\n========== {name} ==========")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    predictions = cross_val_predict(
        pipeline, X, y, cv=cv
    )

    accuracy = accuracy_score(y, predictions)
    balanced_accuracy = balanced_accuracy_score(y, predictions)
    macro_f1 = f1_score(
        y, predictions, average="macro", zero_division=0
    )

    results[name] = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1)
    }

    predictions_by_model[name] = predictions

    print("Accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("\nClassification report:")
    print(classification_report(
        y, predictions, labels=[1, 2, 3, 4], zero_division=0
    ))

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_model_name = name

# 6. CONFUSION MATRIX
best_predictions = predictions_by_model[best_model_name]

matrix = confusion_matrix(
    y, best_predictions, labels=[1, 2, 3, 4]
)

pd.DataFrame(
    matrix,
    index=["Actual_1", "Actual_2", "Actual_3", "Actual_4"],
    columns=["Predicted_1", "Predicted_2", "Predicted_3", "Predicted_4"]
).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

# 7. TRAIN FINAL MODEL ON ALL AVAILABLE PHENOTYPE RECORDS
best_classifier = models[best_model_name]

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", best_classifier)
])

final_pipeline.fit(X, y)

joblib.dump({
    "pipeline": final_pipeline,
    "features": X.columns.tolist(),
    "target": "Phenotype",
    "classes": [1, 2, 3, 4],
    "model_name": best_model_name,
    "cv_metrics": results[best_model_name],
    "clinical_validity": "Not independently established"
}, OUTPUT_DIR / "phenotype_classifier.joblib")

# 8. SAVE RESULTS
summary = {
    "project": "AI-Based PCOS Prediction and Phenotype Classification System",
    "mode": "Provisional phenotype classification experiment",
    "records": int(len(df)),
    "class_distribution": {
        str(k): int(v)
        for k, v in y.value_counts().sort_index().items()
    },
    "excluded_columns": excluded,
    "feature_count": int(X.shape[1]),
    "validation": "Stratified 5-fold cross-validation",
    "model_comparison": results,
    "best_model": best_model_name,
    "best_model_metrics": results[best_model_name],
    "phenotype_mapping": "Labels 1-4 have not been independently verified as Rotterdam A-D",
    "limitations": [
        "Phenotype label mapping is unverified.",
        "Clinical validation of labels is not established.",
        "O_flag, H_flag, P_flag and PCOS_YN were excluded.",
        "Other predictors may still be related to label derivation.",
        "Dataset is small and imbalanced.",
        "Results are experimental, not clinically validated."
    ]
}

with open(OUTPUT_DIR / "phenotype_results.json", "w") as f:
    json.dump(summary, f, indent=4)

with open(OUTPUT_DIR / "phenotype_report.txt", "w") as f:
    f.write("PCOS PHENOTYPE CLASSIFICATION REPORT\n")
    f.write("=" * 45 + "\n\n")
    f.write(f"Best model: {best_model_name}\n\n")

    for name, metrics in results.items():
        f.write(f"\n{name}\n")
        for metric, value in metrics.items():
            f.write(f"{metric}: {value:.4f}\n")

    f.write("\nBest model classification report:\n")
    f.write(classification_report(
        y, best_predictions, labels=[1, 2, 3, 4], zero_division=0
    ))

    f.write("\n\nLimitations:\n")
    for item in summary["limitations"]:
        f.write("- " + item + "\n")

# 9. FINAL OUTPUT
print("\n========== MODEL COMPARISON ==========")

for name, metrics in results.items():
    print(
        f"{name}: Accuracy={metrics['accuracy']:.4f}, "
        f"Macro-F1={metrics['macro_f1']:.4f}"
    )

print("\nBest model:", best_model_name)
print("\nFiles saved in:", OUTPUT_DIR)
print("- phenotype_classifier.joblib")
print("- phenotype_results.json")
print("- phenotype_report.txt")
print("- confusion_matrix.csv")
print("\nPhenotype classification experiment completed.")
