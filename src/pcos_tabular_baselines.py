from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             RocCurveDisplay)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCOS_data_without_infertility.xlsx"
OUT = ROOT / "outputs"
TARGET = "PCOS (Y/N)"

# Deliberately separated feature groups. Follicle/ultrasound measurements are not
# included in the clinical branch. Patient identifiers and target are never features.
CLINICAL = [
    "Age (yrs)", "Weight (Kg)", "Height(Cm)", "BMI", "Pulse rate(bpm)",
    "RR (breaths/min)", "Hb(g/dl)", "Cycle(R/I)", "Cycle length(days)",
    "Marraige Status (Yrs)", "Pregnant(Y/N)", "No. of aborptions",
    "Hip(inch)", "Waist(inch)", "Waist:Hip Ratio", "Weight gain(Y/N)",
    "hair growth(Y/N)", "Skin darkening (Y/N)", "Hair loss(Y/N)",
    "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)",
    "BP _Systolic (mmHg)", "BP _Diastolic (mmHg)",
]
HORMONAL = [
    "I   beta-HCG(mIU/mL)", "II    beta-HCG(mIU/mL)", "FSH(mIU/mL)",
    "LH(mIU/mL)", "FSH/LH", "TSH (mIU/L)", "AMH(ng/mL)",
    "PRL(ng/mL)", "Vit D3 (ng/mL)", "PRG(ng/mL)",
]


def clean_columns(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    return df


def make_model(kind):
    estimators = {
        "LogisticRegression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42,
                                                 class_weight="balanced", min_samples_leaf=2),
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    }
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", estimators[kind]),
    ])


def run_group(df, group_name, features):
    features = [f for f in features if f in df.columns]
    if len(features) < 2:
        print(f"Skipping {group_name}: not enough matching columns. Found {features}")
        return []
    X = df[features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    keep = y.isin([0, 1])
    X, y = X.loc[keep], y.loc[keep]
    if y.nunique() != 2:
        print(f"Skipping {group_name}: target does not contain both classes.")
        return []
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    rows, fitted = [], {}
    for kind in ["LogisticRegression", "RandomForest", "SVM"]:
        model = make_model(kind)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        row = {
            "feature_group": group_name, "model": kind,
            "n_features": len(features), "n_train": len(X_train), "n_test": len(X_test),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
        }
        rows.append(row); fitted[kind] = (model, row, pred, prob)
        safe = f"{group_name.lower()}_{kind.lower()}"
        joblib.dump({"pipeline": model, "features": features, "target": TARGET,
                     "test_metrics": row}, OUT / f"{safe}.joblib")
        (OUT / f"{safe}_classification_report.txt").write_text(
            classification_report(y_test, pred, zero_division=0), encoding="utf-8"
        )
        cm = confusion_matrix(y_test, pred)
        plt.figure(figsize=(4.5, 4)); plt.imshow(cm)
        plt.title(f"{group_name} - {kind}\nConfusion matrix")
        plt.xlabel("Predicted label"); plt.ylabel("Actual label")
        for (i, j), value in np.ndenumerate(cm): plt.text(j, i, str(value), ha="center", va="center")
        plt.xticks([0, 1], ["No PCOS", "PCOS"]); plt.yticks([0, 1], ["No PCOS", "PCOS"])
        plt.tight_layout(); plt.savefig(OUT / f"{safe}_confusion_matrix.png", dpi=160); plt.close()
        RocCurveDisplay.from_predictions(y_test, prob)
        plt.title(f"{group_name} - {kind} ROC curve")
        plt.tight_layout(); plt.savefig(OUT / f"{safe}_roc_curve.png", dpi=160); plt.close()
    best_name = max(fitted, key=lambda k: fitted[k][1]["roc_auc"])
    best_model, best_row, _, _ = fitted[best_name]
    # Permutation importance is calculated on the held-out set for the selected model.
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(best_model, X_test, y_test, n_repeats=10,
                                random_state=42, scoring="roc_auc")
    imp = pd.DataFrame({"feature": features, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(OUT / f"{group_name.lower()}_permutation_importance.csv", index=False)
    plt.figure(figsize=(8, max(4, min(9, len(imp) * .28))))
    top = imp.head(15).sort_values("importance_mean")
    plt.barh(top["feature"], top["importance_mean"])
    plt.xlabel("Mean decrease in ROC-AUC after permutation")
    plt.title(f"{group_name}: top permutation features ({best_name})")
    plt.tight_layout(); plt.savefig(OUT / f"{group_name.lower()}_feature_importance.png", dpi=160); plt.close()
    print(f"{group_name}: best model by holdout ROC-AUC = {best_name} ({best_row['roc_auc']:.3f})")
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    df = clean_columns(pd.read_excel(DATA, sheet_name="Full_new"))
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found. Columns: {list(df.columns)}")
    print(f"Loaded {df.shape[0]} records and {df.shape[1]} columns.")
    print("Target counts:", df[TARGET].value_counts(dropna=False).to_dict())
    results = run_group(df, "Clinical", CLINICAL) + run_group(df, "Hormonal", HORMONAL)
    metrics = pd.DataFrame(results)
    metrics.to_csv(OUT / "model_metrics.csv", index=False)
    (OUT / "run_summary.json").write_text(json.dumps({
        "dataset": DATA.name, "sheet": "Full_new", "rows": len(df),
        "target_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().items()},
        "split": "single stratified 80:20 holdout; random_state=42",
        "warning": "Exploratory research results; not clinical validation or a diagnostic tool."
    }, indent=2), encoding="utf-8")
    print("\nMetrics:\n", metrics.to_string(index=False))
    print(f"\nAll outputs saved to {OUT}")

if __name__ == "__main__":
    main()
