from data_inspection import main as inspect_main
from pcos_tabular_baselines import main as baseline_main
from phenotype_audit import main as phenotype_main

if __name__ == "__main__":
    print("\n[1/3] Inspecting clinical dataset...")
    inspect_main()
    print("\n[2/3] Training clinical and hormonal baseline models...")
    baseline_main()
    print("\n[3/3] Auditing phenotype labels...")
    phenotype_main()
    print("\nDONE. Check the outputs/ folder.")
