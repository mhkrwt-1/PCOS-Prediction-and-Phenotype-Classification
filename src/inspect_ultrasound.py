
import pandas as pd
import re
from pathlib import Path

base_path = Path("data/ultrasound/updated train dataset")
df = pd.read_excel(base_path / "class_label.xlsx")

df = df.dropna(subset=["imagePath"]).copy()

# Extract the number before 'image' as a possible patient ID
df["possible_patient_id"] = (
    df["imagePath"]
    .astype(str)
    .str.extract(r"^(\d+)image", flags=re.IGNORECASE)[0]
)

print("\n========== FILENAME PATTERNS ==========")
print(df[["imagePath", "possible_patient_id"]].head(20).to_string(index=False))

print("\n========== PATIENT ID CHECK ==========")
print("Rows with extracted IDs:", df["possible_patient_id"].notna().sum())
print("Unique possible patient IDs:", df["possible_patient_id"].nunique())
print("Rows without an extracted ID:", df["possible_patient_id"].isna().sum())

print("\n========== IMAGES PER PATIENT ==========")
counts = df["possible_patient_id"].value_counts()

print(counts.describe())
print("\nPatients with the most images:")
print(counts.head(10).to_string())

df = pd.read_excel(
    "data/ultrasound/updated train dataset/class_label.xlsx"
)

print("\n========== COMPLETE LABEL CROSS-TABULATION ==========")

print(
    pd.crosstab(
        df.iloc[:, 1],
        df.iloc[:, 2],
        margins=True
    ).to_string()
)