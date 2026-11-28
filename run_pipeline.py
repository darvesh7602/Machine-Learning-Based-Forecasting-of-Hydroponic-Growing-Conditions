"""
Master pipeline runner for the Predictive Analytics Dashboard for Indoor
Farming Resource Management (FYP II).

Runs every stage in order, from raw Excel workbooks to trained models and
evaluation artefacts, and checks each stage actually produced its expected
output before moving to the next -- so a silent failure partway through
doesn't produce a misleading "success" at the end.

Usage:
    cd fyp_pipeline/outputs
    python3 ../scripts/run_pipeline.py

All intermediate and final files are written into this 'outputs' folder.
"""

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent

STAGES = [
    ("01_reshape.py", ["portable_water_quality_long.csv", "environmental_sensor_hourly.csv"]),
    ("02_clean.py", ["hydrogrownet_cleaned.csv"]),
    ("03_eda.py", ["summary_statistics.csv", "correlation_heatmap.png"]),
    ("04_feature_engineering.py", ["hydrogrownet_features.csv"]),
    ("05_knowledge_contribution.py", ["hydrogrownet_with_gehs.csv", "resource_efficiency_by_group.csv"]),
    ("06_train_models.py", ["rf_model_pH.joblib", "anomaly_scores.csv"]),
    ("07_evaluate_models.py", ["predicted_vs_actual.png", "evaluation_summary.txt"]),
    ("08_report_figures.py", ["fig_pipeline.png", "fig_gehs_vs_weight.png", "gehs_validation.txt"]),
]


def run_stage(script_name, expected_outputs):
    print(f"\n{'=' * 60}")
    print(f"STAGE: {script_name}")
    print("=" * 60)
    start = time.time()

    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name)],
        capture_output=True, text=True
    )
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"FAILED ({elapsed:.1f}s). Stderr:\n{result.stderr[-2000:]}")
        return False

    missing = [f for f in expected_outputs if not Path(f).exists()]
    if missing:
        print(f"FAILED ({elapsed:.1f}s): expected output(s) not found: {missing}")
        return False

    print(f"OK ({elapsed:.1f}s). Verified outputs: {expected_outputs}")
    return True


def main():
    print("Starting full FYP II pipeline run...")
    print(f"Working directory: {Path.cwd()}")

    for script_name, expected_outputs in STAGES:
        success = run_stage(script_name, expected_outputs)
        if not success:
            print(f"\nPipeline stopped at {script_name}. Fix the error above and re-run.")
            sys.exit(1)

    print(f"\n{'=' * 60}")
    print("PIPELINE COMPLETE -- all 8 stages ran successfully.")
    print("=" * 60)
    print(f"All outputs are in: {Path.cwd()}")


if __name__ == "__main__":
    main()
