from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCOS_data_without_infertility.xlsx"
OUT = ROOT / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_excel(DATA, sheet_name="Full_new")
    df.columns = df.columns.astype(str).str.strip()
    print("\n=== DATASET OVERVIEW ===")
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print("\nTarget distribution:")
    print(df["PCOS (Y/N)"].value_counts(dropna=False).sort_index())
    print("\nMissing values (top 20):")
    print(df.isna().sum().sort_values(ascending=False).head(20))
    print("\nColumn names:")
    for col in df.columns:
        print("-", col)
    df.isna().sum().rename("missing_count").to_csv(OUT / "missing_values.csv")
    df["PCOS (Y/N)"].value_counts().sort_index().rename_axis("PCOS (Y/N)").to_csv(OUT / "target_distribution.csv")
    print(f"\nSaved inspection outputs in: {OUT}")

if __name__ == "__main__":
    main()
