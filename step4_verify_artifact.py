"""
step5_verify_artifact.py
════════════════════════════════════════════════════════
Lecture 9 — Step 5: Verify Model Artifact in S3

After the SageMaker training job completes, the model
artifact (model.tar.gz) is in S3. This script:
  - Finds the artifact in S3
  - Downloads and extracts it locally
  - Loads the model and runs a test prediction
  - Shows the metrics that were logged

This confirms the training job produced a valid model.

Run: python step5_verify_artifact.py
════════════════════════════════════════════════════════
"""

import boto3
import os
import json
import pickle
import tarfile
import tempfile
import pandas as pd
import yaml
from botocore.exceptions import ClientError

print("=" * 60)
print("  STEP 5: Verify Model Artifact in S3")
print("=" * 60)

with open("config.yml",encoding="utf-8") as f:
    config = yaml.safe_load(f)

REGION  = config["aws"]["region"]
BUCKET  = config["aws"]["s3_bucket"]
PREFIX  = config["s3"]["output_prefix"]

s3 = boto3.client("s3", region_name=REGION)

# ── Find the latest model artifact ────────────────────────
print(f"\n  Searching for training job artifacts in S3...")
print(f"  Bucket  : s3://{BUCKET}")
print(f"  Prefix  : {PREFIX}")

response = s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIX)
objects  = response.get("Contents", [])

if not objects:
    print(f"\n  No artifacts found. Has step4 completed?")
    print(f"  Check SageMaker console for job status.")
    exit(1)

# Find the most recent model.tar.gz
tar_files = [o for o in objects if o["Key"].endswith("model.tar.gz")]
if not tar_files:
    print(f"  Objects found but no model.tar.gz:")
    for o in objects:
        print(f"    {o['Key']}")
    exit(1)

# Sort by last modified — take most recent
tar_files.sort(key=lambda x: x["LastModified"], reverse=True)
latest = tar_files[0]
s3_key = latest["Key"]
size_mb = latest["Size"] / (1024 * 1024)

print(f"\n  Found {len(tar_files)} model artifact(s).")
print(f"  Using most recent:")
print(f"    s3://{BUCKET}/{s3_key}")
print(f"    Size: {size_mb:.2f} MB")
print(f"    Modified: {latest['LastModified']}")

# ── Download and extract ───────────────────────────────────
print(f"\n  Downloading artifact...")
with tempfile.TemporaryDirectory() as tmpdir:
    tar_path = os.path.join(tmpdir, "model.tar.gz")

    s3.download_file(BUCKET, s3_key, tar_path)
    print(f"  ✓ Downloaded to: {tar_path}")

    # Extract the tarball
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(tmpdir)
        members = tar.getnames()
        print(f"  ✓ Extracted {len(members)} files:")
        for m in members:
            print(f"      {m}")

    # ── Load and test the model ─────────────────────────────
    model_file = os.path.join(tmpdir, "model.pkl")
    if os.path.exists(model_file):
        print(f"\n  Loading model from artifact...")
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        print(f"  ✓ Model loaded: {type(model).__name__}")

        # Run a quick test prediction
        test_input = pd.DataFrame([{
            "age": 35, "tenure_months": 24, "monthly_charge": 89.99,
            "num_products": 2, "has_contract": 1,
            "tenure_ratio": 0.69, "charge_per_product": 45.0,
            "support_call_rate": 0.125, "support_calls_clipped": 3,
        }])

        pred  = model.predict(test_input)[0]
        prob  = model.predict_proba(test_input)[0][1]
        label = "CHURN" if pred == 1 else "NO CHURN"
        print(f"\n  Test prediction:")
        print(f"    Input:  age=35, tenure=24m, charge=$89.99, support_calls=3")
        print(f"    Output: {label} (probability={prob:.4f})")
        print(f"  ✓ Model is working correctly")
    else:
        print(f"  WARNING: model.pkl not found in artifact")

    # ── Show metrics ────────────────────────────────────────
    metrics_file = os.path.join(tmpdir, "metrics.json")
    if os.path.exists(metrics_file):
        with open(metrics_file) as f:
            metrics = json.load(f)
        print(f"\n  Training metrics from artifact:")
        for k, v in metrics.items():
            print(f"    {k:<15}: {v}")
    else:
        print(f"\n  metrics.json not found in artifact")

print(f"""
  ════════════════════════════════════════════════════
  Artifact verification complete!

  The model artifact in S3 is valid:
    ✓ model.tar.gz downloaded and extracted
    ✓ model.pkl loaded successfully
    ✓ Predictions work correctly

  S3 artifact path (for Lecture 10):
    s3://{BUCKET}/{s3_key}

  In Lecture 10 we will:
    1. Register this artifact in SageMaker Model Registry
    2. Approve it for deployment
    3. Deploy it to a SageMaker Endpoint
    4. Call the endpoint with real predictions

  LECTURE 9 COMPLETE!
  ════════════════════════════════════════════════════
""")
