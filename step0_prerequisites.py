"""
step0_prerequisites.py
════════════════════════════════════════════════════════
Lecture 9 — Prerequisites Setup
Run this ONCE before any other step.

This script:
  1. Verifies AWS CLI is configured correctly
  2. Creates the S3 bucket
  3. Creates the SageMaker IAM execution role
  4. Creates the ECR repository for the training image
  5. Prints a summary of everything created

Run: python step0_prerequisites.py
════════════════════════════════════════════════════════
"""

import boto3
import json
import sys
import yaml
from botocore.exceptions import ClientError

print("=" * 60)
print("  STEP 0: Prerequisites Setup")
print("  Run once before any other demo step")
print("=" * 60)

# ── Load config ───────────────────────────────────────────
with open("config.yml",encoding="utf-8") as f:
    config = yaml.safe_load(f)

REGION     = config["aws"]["region"]
BUCKET     = config["aws"]["s3_bucket"]
ACCOUNT_ID = config["aws"]["account_id"]
ROLE_NAME  = "SageMakerExecutionRole"
ECR_REPO   = config["ecr"]["repository_name"]

print(f"\n  Config loaded:")
print(f"    Region     : {REGION}")
print(f"    S3 Bucket  : {BUCKET}")
print(f"    Account ID : {ACCOUNT_ID}")
print(f"    IAM Role   : {ROLE_NAME}")
print(f"    ECR Repo   : {ECR_REPO}")

# ── Verify AWS credentials ────────────────────────────────
print(f"\n  Checking AWS credentials...")
try:
    sts = boto3.client("sts", region_name=REGION)
    identity = sts.get_caller_identity()
    actual_account = identity["Account"]
    caller_arn     = identity["Arn"]
    print(f"    Authenticated as: {caller_arn}")
    print(f"    Account ID: {actual_account}")
    if actual_account != ACCOUNT_ID:
        print(f"\n  WARNING: config.yaml account_id ({ACCOUNT_ID}) doesn't match")
        print(f"  actual account ({actual_account}). Updating config...")
        ACCOUNT_ID = actual_account
    print(f"    ✓ AWS credentials OK")
except Exception as e:
    print(f"\n  ERROR: AWS credentials not configured.")
    print(f"  Run: aws configure")
    print(f"  Then set your Access Key ID, Secret, and region us-east-1")
    sys.exit(1)

# ── Create S3 Bucket ─────────────────────────────────────
print(f"\n  Creating S3 bucket: {BUCKET}...")
s3 = boto3.client("s3", region_name=REGION)
try:
    if REGION == "us-east-1":
        s3.create_bucket(Bucket=BUCKET)
    else:
        s3.create_bucket(
            Bucket=BUCKET,
            CreateBucketConfiguration={"LocationConstraint": REGION}
        )
    # Enable versioning for the bucket
    s3.put_bucket_versioning(
        Bucket=BUCKET,
        VersioningConfiguration={"Status": "Enabled"}
    )
    print(f"    ✓ Bucket created: s3://{BUCKET}")
except ClientError as e:
    if e.response["Error"]["Code"] in ["BucketAlreadyOwnedByYou", "BucketAlreadyExists"]:
        print(f"    ✓ Bucket already exists: s3://{BUCKET}")
    else:
        print(f"    ERROR: {e}")
        sys.exit(1)

# ── Create SageMaker IAM Role ─────────────────────────────
print(f"\n  Creating IAM role: {ROLE_NAME}...")
iam = boto3.client("iam", region_name=REGION)

# Trust policy — allows SageMaker service to assume this role
trust_policy = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "sagemaker.amazonaws.com"},
            "Action": "sts:AssumeRole"
        }
    ]
}

# Create the role
try:
    role = iam.create_role(
        RoleName=ROLE_NAME,
        AssumeRolePolicyDocument=json.dumps(trust_policy),
        Description="SageMaker execution role for MLOps course",
    )
    role_arn = role["Role"]["Arn"]
    print(f"    ✓ Role created: {role_arn}")
except ClientError as e:
    if e.response["Error"]["Code"] == "EntityAlreadyExists":
        role = iam.get_role(RoleName=ROLE_NAME)
        role_arn = role["Role"]["Arn"]
        print(f"    ✓ Role already exists: {role_arn}")
    else:
        print(f"    ERROR: {e}")
        sys.exit(1)

# Attach required AWS managed policies
managed_policies = [
    "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
    "arn:aws:iam::aws:policy/AmazonS3FullAccess",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryFullAccess",
]
for policy_arn in managed_policies:
    try:
        iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy_arn)
        policy_name = policy_arn.split("/")[-1]
        print(f"    ✓ Attached: {policy_name}")
    except ClientError as e:
        print(f"    Policy already attached or error: {e.response['Error']['Code']}")

# ── Create ECR Repository ─────────────────────────────────
print(f"\n  Creating ECR repository: {ECR_REPO}...")
ecr = boto3.client("ecr", region_name=REGION)
try:
    ecr.create_repository(
        repositoryName=ECR_REPO,
        imageScanningConfiguration={"scanOnPush": True},
    )
    print(f"    ✓ ECR repository created: {ECR_REPO}")
except ClientError as e:
    if e.response["Error"]["Code"] == "RepositoryAlreadyExistsException":
        print(f"    ✓ ECR repository already exists: {ECR_REPO}")
    else:
        print(f"    ERROR: {e}")

ECR_URI = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/{ECR_REPO}"

# ── Summary ───────────────────────────────────────────────
print(f"""
  
  Prerequisites Complete!

  Resources created:
    S3 Bucket  : s3://{BUCKET}
    IAM Role   : {role_arn}
    ECR Repo   : {ECR_URI}

  UPDATE config.yaml with these values:
    aws.account_id:          {ACCOUNT_ID}
    sagemaker.role_arn:      {role_arn}

  Next: python step1_run_local.py
 
""")
