"""
step1_run_local.py
════════════════════════════════════════════════════════
Lecture 9 — Step 1: Run Training Pipeline Locally

Always verify locally before submitting to SageMaker.
Local runs are instant to debug. SageMaker runs take
3-5 minutes just to provision the instance.

What this does:
  - Calls train.py with local paths
  - Logs to your local MLflow server
  - Saves model to local models/ folder
  - Prints metrics so you know what to expect on SageMaker

Run: python step1_run_local.py
════════════════════════════════════════════════════════
"""

import subprocess
import sys
import os
import yaml

print("=" * 60)
print("  STEP 1: Run Training Pipeline Locally")
print("=" * 60)

# ── Load config ───────────────────────────────────────────
with open("config.yml",encoding="utf-8") as f:
    config = yaml.safe_load(f)

hp     = config["hyperparameters"]
local  = config["local"]

# ── Verify prerequisites ──────────────────────────────────
print("\n  Checking prerequisites...")

if not os.path.exists(local["data_path"]):
    print(f"  ERROR: Data file not found: {local['data_path']}")
   
    sys.exit(1)
print(f"  ✓ Data found: {local['data_path']}")

os.makedirs(local["output_path"], exist_ok=True)
print(f"  ✓ Output path ready: {local['output_path']}")

# ── Build the command ─────────────────────────────────────
cmd = [
    sys.executable, "train.py",
    "--data-path",       local["data_path"],
    "--output-path",     local["output_path"],
    "--n-estimators",    str(hp["n_estimators"]),
    "--max-depth",       str(hp["max_depth"]),
    "--learning-rate",   str(hp["learning_rate"]),
    "--test-size",       str(hp["test_size"]),
    "--random-state",    str(hp["random_state"]),
    "--experiment-name", hp["experiment_name"],
    "--mlflow-tracking-uri", local["mlflow_uri"],
]

print(f"\n  Running command:")
print(f"  {' '.join(cmd)}")
print(f"\n  Output:")
print(f"  {'-'*50}")

# ── Run the training script ───────────────────────────────
result = subprocess.run(cmd, text=True)

print(f"  {'-'*50}")
if result.returncode == 0:
    print(f"""
  ✓ Local training complete!

  What was created:
    {local['output_path']}model.pkl      ← trained model
    {local['output_path']}metrics.json   ← evaluation metrics

  MLflow run logged to: {local['mlflow_uri']}
  Open http://localhost:5000 → churn-sagemaker experiment

  This SAME train.py will run inside SageMaker.
  The only difference: SageMaker passes different paths.

  Next: python step2_upload_to_s3.py
""")
else:
    print(f"  ERROR: Training failed with exit code {result.returncode}")
    sys.exit(1)
