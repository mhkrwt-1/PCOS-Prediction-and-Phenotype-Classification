from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCOS_with_phenotypes.csv"
OUT = ROOT / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))
    if "Phenotype" not in df.columns:
        print("No Phenotype column found; supervised phenotype training is not possible.")
        return
    print("Phenotype value counts:")
    print(df["Phenotype"].value_counts(dropna=False).sort_index())
    flags = [c for c in ["O_flag", "H_flag", "P_flag"] if c in df.columns]
    if flags:
        print("\nFlag combinations by phenotype:")
        print(df.groupby("Phenotype")[flags].agg(lambda x: sorted(x.dropna().unique())).to_string())
    # The provided file contains numeric labels 0-4 and O/H/P flags. Without
    # a source/data dictionary establishing how labels were assigned, we must
    # not rename these to Rotterdam A/B/C/D or report medical validity.
    note = """PHENOTYPE DATA AUDIT\n\nThe CSV contains a Phenotype column with numeric values. It also contains O_flag, H_flag and P_flag columns. The source definition and clinical validation of these labels have not been independently established.\n\nDo NOT assume values 1-4 mean Rotterdam phenotypes A-D, and do NOT train/report a phenotype classifier as medically valid until the dataset documentation confirms: (1) exact phenotype mapping, (2) Rotterdam criteria used, (3) label derivation and clinical review, and (4) whether flag columns directly define the target.\n\nIf labels are generated from the same O/H/P flags, using those flags as predictors would be target leakage. This project therefore audits the labels but does not claim validated phenotype classification.\n"""
    (OUT / "phenotype_label_audit.txt").write_text(note, encoding="utf-8")
    print("\nIMPORTANT: label audit saved. No phenotype model is trained because label provenance/mapping is unverified.")

if __name__ == "__main__":
    main()
