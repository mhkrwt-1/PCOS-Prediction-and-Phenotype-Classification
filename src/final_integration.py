from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

sections = []

def add_json(title, path):
    p = ROOT / path
    sections.append(f"\n{'='*65}\n{title}\n{'='*65}\n")
    if p.exists():
        try:
            data = json.loads(p.read_text())
            sections.append(json.dumps(data, indent=2, default=str))
        except Exception:
            sections.append(p.read_text())
    else:
        sections.append("Result file not found.")

def add_text(title, path):
    p = ROOT / path
    sections.append(f"\n{'='*65}\n{title}\n{'='*65}\n")
    sections.append(p.read_text() if p.exists() else "Result file not found.")

add_json("ULTRASOUND CNN RESULTS", "output/ultrasound/ultrasound_metrics.json")
add_json("CLINICAL-HORMONAL FUSION DEMONSTRATION", "output/fusion/fusion_demo_results.json")
add_text("FUSION EXPLANATION", "output/fusion/fusion_explanation.txt")
add_json("PHENOTYPE CLASSIFICATION RESULTS", "output/phenotype/phenotype_results.json")
add_text("PHENOTYPE CLASSIFICATION REPORT", "output/phenotype/phenotype_report.txt")

sections.append("""
=================================================================
PROJECT ARCHITECTURE AND IMPORTANT LIMITATIONS
=================================================================

Project: AI-Based PCOS Prediction and Phenotype Classification System

Implemented modules:
1. Clinical PCOS prediction using tabular machine learning.
2. Hormonal PCOS prediction using tabular machine learning.
3. Ultrasound PCO-visibility classification using a CNN.
4. Clinical-hormonal late-fusion demonstration.
5. Separate phenotype classification experiment.

Interpretation and limitations:
- The clinical and hormonal branches use the same source dataset and split configuration.
- The current fusion demonstration is an illustrative prototype, not a calibrated clinical risk score.
- The ultrasound dataset has no verified patient-level linkage to the tabular dataset.
- Ultrasound PCO visibility alone does not establish a PCOS diagnosis.
- Phenotype labels have not been independently verified against documented Rotterdam criteria.
- Phenotype classification results are preliminary and may be affected by proxy or feature leakage.
- The phenotype model is a separate experiment; it has not been validated as a same-patient downstream stage of the fusion model.
- This system is an academic research prototype, not a medical diagnostic tool.

All module results should be interpreted with these limitations.
""")

report = "\n".join(sections)
path = OUT / "FINAL_PROJECT_REPORT.txt"
path.write_text(report, encoding="utf-8")

print("\nFINAL PROJECT REPORT CREATED")
print(path)
print("\nModules included:")
print("- Ultrasound CNN")
print("- Clinical-hormonal fusion")
print("- Phenotype classification")
print("\nOpen output/FINAL_PROJECT_REPORT.txt to view the report.")
