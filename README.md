# AI-Based PCOS Prediction and Phenotype Classification System

## VS Code setup (Windows + WSL2 Ubuntu)

This project is designed to be edited in VS Code and executed using the Ubuntu environment you already have through WSL2. Your existing Windows `.venv` is not used or modified.

1. Extract this ZIP to your Desktop (it creates a folder named `PCOS_Project_VSCode`).
2. Open Ubuntu/WSL from the Start menu, or open PowerShell and type `wsl`.
3. In the Ubuntu terminal, run:

```bash
cd /mnt/c/Users/virma/OneDrive/Desktop/PCOS_Project_VSCode
code .
```

If `code .` is not recognised, open VS Code on Windows, install the **WSL** extension by Microsoft, then reopen the folder from the WSL terminal.

4. In VS Code, make sure the bottom-left corner says `WSL: Ubuntu`. Open **Terminal → New Terminal**. Run these commands one at a time:

```bash
python3 --version
sudo apt update
sudo apt install -y python3-venv python3-pip
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

5. Run the full project:

```bash
python src/run_project.py
```

The first run may take a few minutes. Results, plots, reports and saved model files will be written into `outputs/`.

## What is included

- `data/PCOS_data_without_infertility.xlsx`: clinical dataset (sheet `Full_new`).
- `data/PCOS_with_phenotypes.csv`: dataset whose phenotype labels need provenance verification.
- `data/PCOS_infertility.csv`: supplementary source file; not merged into the main dataset.
- `src/data_inspection.py`: dataset shape, target distribution and missing-value inspection.
- `src/pcos_tabular_baselines.py`: separate clinical and hormonal Logistic Regression, Random Forest and SVM baselines; holdout metrics, confusion matrices, ROC curves, saved pipelines and permutation importance.
- `src/phenotype_audit.py`: audits the numeric phenotype labels; deliberately does not invent a Rotterdam A/B/C/D mapping.
- `src/run_project.py`: runs the complete workflow.

## Important research limitations

1. The clinical and hormonal models are separate experiments. They are **not** a fused multimodal model.
2. The supplied phenotype CSV contains numeric `Phenotype` values and O/H/P flag columns. Until the original label definitions and clinical validation are confirmed, values 1–4 must not be presented as Rotterdam phenotypes A–D. If flags generated the labels, using them as model inputs would cause target leakage.
3. The ultrasound archive is not included in this starter ZIP and no ultrasound CNN is claimed as implemented.
4. The reported metrics use one stratified 80:20 holdout split (random state 42). They are exploratory and need stronger validation, such as repeated/cross-validation and external data, before research or clinical claims.
5. This is an educational research prototype, **not a medical diagnostic tool**. It must not be used to diagnose, rule out PCOS, or guide treatment.

## Troubleshooting

- If the terminal says `python: command not found`, use `python3` for the venv creation command, then activate `.venv-linux`; after activation, `python` should work.
- If VS Code opens in Windows mode, use the command palette and select **WSL: Reopen Folder in WSL**.
- Do not disable Windows security features to make the old Windows virtual environment work. This project uses a separate Linux virtual environment.
