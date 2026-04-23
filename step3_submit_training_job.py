"""
step4_submit_training_job.py
════════════════════════════════════════════════════════
Lecture 9 — Step 4: Submit SageMaker Training Job

This is the main demo step. Creates a SageMaker
Estimator and submits a training job.

What happens after you run this:
  1. SageMaker provisions an EC2 instance
  2. Pulls your container image from ECR
  3. Downloads churn.csv from S3 to the instance
  4. Runs train.py with your hyperparameters
  5. Uploads model.pkl + metrics.json to S3
  6. Terminates the instance (billing stops)

Watch it live:
  AWS Console → SageMaker → Training Jobs

Run: python step4_submit_training_job.py
════════════════════════════════════════════════════════
"""

import boto3
import sagemaker
import yaml
import json
from sagemaker.estimator import Estimator
from datetime import datetime

print("=" * 60)
print("  STEP 4: Submit SageMaker Training Job")
print("=" * 60)

# ── Load config ───────────────────────────────────────────
with open("config.yml",encoding="utf-8") as f:
    config = yaml.safe_load(f)

REGION      = config["aws"]["region"]
BUCKET      = config["aws"]["s3_bucket"]
ACCOUNT_ID  = config["aws"]["account_id"]
ECR_REPO    = config["ecr"]["repository_name"]
IMAGE_TAG   = config["ecr"]["image_tag"]
ROLE_ARN    = config["sagemaker"]["role_arn"]
hp          = config["hyperparameters"]

ECR_URI     = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/{ECR_REPO}:{IMAGE_TAG}"
S3_DATA     = f"s3://{BUCKET}/{config['s3']['data_prefix']}"
S3_OUTPUT   = f"s3://{BUCKET}/{config['s3']['output_prefix']}"
JOB_NAME    = f"churn-training-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

print(f"\n  Configuration:")
print(f"    Job name      : {JOB_NAME}")
print(f"    ECR image     : {ECR_URI}")
print(f"    IAM role      : {ROLE_ARN}")
print(f"    Instance type : {config['sagemaker']['instance_type']}")
print(f"    Training data : {S3_DATA}")
print(f"    Output path   : {S3_OUTPUT}")
print(f"    Max runtime   : {config['sagemaker']['max_run']} seconds")
print(f"    Spot instances: {config['sagemaker']['use_spot_instances']}")

# ── Verify IAM role ───────────────────────────────────────
print(f"\n  Verifying IAM role...")
if "CHANGEME" in ROLE_ARN or "123456789012" in ROLE_ARN:
    print(f"  ERROR: Update sagemaker.role_arn in config.yaml")
    print(f"  Run step0_prerequisites.py to create the role")
    exit(1)

iam = boto3.client("iam", region_name=REGION)
try:
    role_name = ROLE_ARN.split("/")[-1]
    iam.get_role(RoleName=role_name)
    print(f"  ✓ IAM role exists: {role_name}")
except Exception as e:
    print(f"  ERROR: IAM role not found: {e}")
    print(f"  Run step0_prerequisites.py to create it")
    exit(1)

# ── Verify data in S3 ─────────────────────────────────────
print(f"\n  Verifying training data in S3...")
s3 = boto3.client("s3", region_name=REGION)
try:
    objs = s3.list_objects_v2(Bucket=BUCKET, Prefix=config["s3"]["data_prefix"])
    count = objs.get("KeyCount", 0)
    if count == 0:
        print(f"  ERROR: No data found at {S3_DATA}")
        print(f"  Run step2_upload_to_s3.py first")
        exit(1)
    print(f"  ✓ Found {count} file(s) at {S3_DATA}")
except Exception as e:
    print(f"  ERROR checking S3: {e}")
    exit(1)

# ════════════════════════════════════════════════════════
# CREATE THE ESTIMATOR
# This is the core SageMaker API call — every parameter
# is explained in the comments
# ════════════════════════════════════════════════════════
from sagemaker.sklearn.estimator import SKLearn

print(f"\n  Creating SageMaker SKLearn Estimator...")

sm_session = sagemaker.Session(boto_session=boto3.Session(region_name=REGION))

estimator = SKLearn(
    # Your training script
    entry_point="train.py",
    source_dir=".",

    # IAM role
    role=ROLE_ARN,

    # Instance config
    instance_type=config["sagemaker"]["instance_type"],
    instance_count=config["sagemaker"]["instance_count"],

    # Framework version
    framework_version="1.2-1",
    py_version="py3",

    # S3 output
    output_path=S3_OUTPUT,

    # Hyperparameters (same as before)
    hyperparameters={
        "n-estimators":  hp["n_estimators"],
        "max-depth":     hp["max_depth"],
        "learning-rate": hp["learning_rate"],
        "test-size":     hp["test_size"],
        "random-state":  hp["random_state"],
        "experiment-name": hp["experiment_name"],
    },

    # Runtime configs
    max_run=config["sagemaker"]["max_run"],
    use_spot_instances=config["sagemaker"]["use_spot_instances"],
    max_wait=config["sagemaker"]["max_wait"],

    base_job_name="churn-training",

    sagemaker_session=sm_session,
)

print(f"  ✓ SKLearn Estimator configured")# ════════════════════════════════════════════════════════
# SUBMIT THE JOB
# .fit() sends the job to SageMaker and blocks until done
# Use .fit(wait=False) to submit and continue immediately
# ════════════════════════════════════════════════════════
print(f"\n  Submitting training job to SageMaker...")
print(f"  This will take 5-10 minutes:")
print(f"    ~2 min  - provisioning EC2 instance")
print(f"    ~1 min  - pulling container image from ECR")
print(f"    ~1 min  - downloading data from S3")
print(f"    ~1 min  - training (our dataset is small)")
print(f"    ~30 sec - uploading model artifact to S3")
print(f"\n  Watch progress in AWS Console:")
print(f"    https://console.aws.amazon.com/sagemaker/home?region={REGION}#/jobs")
print(f"\n  CloudWatch logs stream in real time — open while waiting:")
print(f"    https://console.aws.amazon.com/cloudwatch/home?region={REGION}#logsV2:log-groups")
print()

estimator.fit(
    # Dict of channel_name → S3 URI
    # SageMaker downloads this to /opt/ml/input/data/train/
    inputs={"train": S3_DATA},

    # wait=True blocks until the job completes
    # wait=False returns immediately — poll with estimator.latest_training_job.wait()
    wait=True,

    logs=True,   # stream CloudWatch logs to terminal
)

# ── Job complete — show results ───────────────────────────
job_name    = estimator.latest_training_job.name
model_data  = estimator.model_data  # S3 URI of model.tar.gz

print(f"\n  Job complete!")
print(f"  Job name: {job_name}")
print(f"  Model artifact: {model_data}")

# Show training job details
sm_client = boto3.client("sagemaker", region_name=REGION)
job_desc = sm_client.describe_training_job(TrainingJobName=job_name)
status   = job_desc["TrainingJobStatus"]
duration = job_desc.get("TrainingTimeInSeconds", "N/A")
billable = job_desc.get("BillableTimeInSeconds", "N/A")

# Estimate cost
if isinstance(billable, int):
    cost_estimate = (billable / 3600) * 0.23  # ml.m5.xlarge rate
    if config["sagemaker"]["use_spot_instances"]:
        cost_estimate *= 0.3  # approx 70% discount
    cost_str = f"~${cost_estimate:.4f}"
else:
    cost_str = "N/A"

print(f"\n  ════════════════════════════════════════════════════")
print(f"  Training Job Summary")
print(f"  ════════════════════════════════════════════════════")
print(f"  Status           : {status}")
print(f"  Training time    : {duration} seconds")
print(f"  Billable time    : {billable} seconds")
print(f"  Estimated cost   : {cost_str}")
print(f"  Model artifact   : {model_data}")
print(f"")
print(f"  Open S3 to see the artifact:")
print(f"    AWS Console → S3 → {BUCKET} → {config['s3']['output_prefix']}")
print(f"")
print(f"  The model.tar.gz contains model.pkl + metrics.json")
print(f"  Lecture 10 will register this artifact in the Model Registry")
print(f"  ════════════════════════════════════════════════════")
