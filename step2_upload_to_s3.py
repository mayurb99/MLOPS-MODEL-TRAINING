"""
step2_upload_to_s3.py
════════════════════════════════════════════════════════
Lecture 9 — Step 2: Upload Training Data to S3

SageMaker reads training data from S3 — not your laptop.
This script uploads churn.csv to your S3 bucket and
prints the S3 URI that the training job will use.

Run: python step2_upload_to_s3.py
════════════════════════════════════════════════════════
"""

import boto3
import os
import sys
import yaml
from botocore.exceptions import ClientError

print("=" * 60)
print("  STEP 2: Upload Training Data to S3")
print("=" * 60)

# ── Load config ───────────────────────────────────────────
with open("config.yml",encoding="utf-8") as f:
    config = yaml.safe_load(f)

REGION      = config["aws"]["region"]
BUCKET      = config["aws"]["s3_bucket"]
LOCAL_FILE  = config["local"]["data_path"]
S3_KEY      = config["s3"]["data_prefix"] + os.path.basename(LOCAL_FILE)
S3_URI      = f"s3://{BUCKET}/{config['s3']['data_prefix']}"

print(f"\n  Config:")
print(f"    Local file : {LOCAL_FILE}")
print(f"    S3 bucket  : {BUCKET}")
print(f"    S3 key     : {S3_KEY}")
print(f"    S3 URI     : {S3_URI}")

# ── Verify local file exists ──────────────────────────────
if not os.path.exists(LOCAL_FILE):
    print(f"\n  ERROR: {LOCAL_FILE} not found.")
    print(f"  Run step1_run_local.py first or copy from lec3_demo_fixed/data/")
    sys.exit(1)

file_size_mb = os.path.getsize(LOCAL_FILE) / (1024 * 1024)
print(f"\n  File size: {file_size_mb:.2f} MB")

# ── Upload to S3 ──────────────────────────────────────────
print(f"\n  Uploading to S3...")
s3 = boto3.client("s3", region_name=REGION)

try:
    s3.upload_file(
        LOCAL_FILE,
        BUCKET,
        S3_KEY,
        ExtraArgs={"ContentType": "text/csv"},
    )
    print(f"  ✓ Upload complete!")

except ClientError as e:
    print(f"\n  ERROR uploading to S3: {e}")
    print(f"  Check your AWS credentials and bucket name in config.yaml")
    sys.exit(1)

# ── Verify upload ─────────────────────────────────────────
print(f"\n  Verifying upload...")
try:
    response = s3.head_object(Bucket=BUCKET, Key=S3_KEY)
    uploaded_size = response["ContentLength"]
    print(f"  ✓ File exists in S3")
    print(f"    Size: {uploaded_size / (1024*1024):.2f} MB")
    print(f"    ETag: {response['ETag']}")
except ClientError as e:
    print(f"  ERROR: File not found in S3 after upload: {e}")
    sys.exit(1)

# ── List bucket contents ──────────────────────────────────
print(f"\n  Current S3 bucket contents:")
response = s3.list_objects_v2(Bucket=BUCKET, Prefix=config["s3"]["data_prefix"])
for obj in response.get("Contents", []):
    size_kb = obj["Size"] / 1024
    print(f"    s3://{BUCKET}/{obj['Key']}  ({size_kb:.1f} KB)")

print(f"""
  ════════════════════════════════════════════════════
  Data uploaded successfully!

  S3 URI for SageMaker training:
    {S3_URI}

  SageMaker will download this to the training instance at:
    /opt/ml/input/data/train/

  Open AWS Console → S3 → {BUCKET} → data/
  to verify the file is there.

  Next: python step3_build_and_push_ecr.py
  ════════════════════════════════════════════════════
""")
