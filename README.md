# Lecture 9 — Training Pipelines (Local + SageMaker)
## Complete Step-by-Step Guide From Zero to Trained Model in S3

---

## Folder Structure

```
lec9_demo/
├── config.yaml                  ← ALL configuration here — edit this first
├── train.py                     ← Production training script
├── Dockerfile.training          ← Training container (separate from serving)
├── requirements-training.txt    ← Training dependencies
├── step0_prerequisites.py       ← Create AWS resources (run once)
├── step1_run_local.py           ← Run training locally first
├── step2_upload_to_s3.py        ← Upload training data to S3
├── step3_build_and_push_ecr.py  ← Build + push training container
├── step4_submit_training_job.py ← Submit SageMaker training job
├── step5_verify_artifact.py     ← Verify model landed in S3
├── data/                        ← Put churn.csv here
│   └── churn.csv
└── models/                      ← Local training output (auto-created)
```

---

## Prerequisites (One-Time Setup)

### 1. AWS Account

Create a free AWS account at https://aws.amazon.com
- Credit card required but free tier covers most basics
- This demo costs approximately $0.02-0.05

### 2. AWS CLI

```bash
pip install awscli
aws configure
```

Enter when prompted:
```
AWS Access Key ID: [from IAM → your user → Security credentials → Create access key]
AWS Secret Access Key: [copy immediately — shown only once]
Default region: us-east-1
Default output format: json
```

Verify:
```bash
aws sts get-caller-identity
# Should print your account ID and ARN
```


### 3. Python Dependencies

```bash
cd lec9_demo
pip install -r requirements-training.txt
```

### 4. Copy churn.csv

```bash
mkdir -p data
cp churn.csv from previous lectures
```

### 6. Start MLflow Server (for Step 1 local training)

```bash
# In a SEPARATE terminal,

mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

---

## Step 0 — Edit config.yaml FIRST

Open `config.yaml` and change these two values:

```yaml
aws:
  s3_bucket: mlops-yourname-CHANGEME   # ← must be globally unique
  account_id: "123456789012"           # ← your 12-digit AWS account ID
```

Your account ID is the number in the `Account` field from:
```bash
aws sts get-caller-identity
```

---

## Step 0 — Create AWS Resources

```bash
python step0_prerequisites.py
```

**What it creates:**
- S3 bucket: `mlops-yourname-...`
- IAM role: `SageMakerExecutionRole`
- ECR repository: `churn-training`

**After running — update config.yaml with the role ARN printed:**

```yaml
sagemaker:
  role_arn: arn:aws:iam::123456789012:role/SageMakerExecutionRole
```

**Expected output:**
```
✓ AWS credentials OK
✓ Bucket created: s3://mlops-yourname-...
✓ Role created: arn:aws:iam::123456789012:role/SageMakerExecutionRole
✓ Attached: AmazonSageMakerFullAccess
✓ ECR repository created: churn-training
```

---

## Step 1 — Run Training Locally

```bash
python step1_run_local.py
```

**What it does:**
Calls `train.py` with local paths. Logs to MLflow. Saves model to `models/`.

**Expected output:**
```
✓ Data found: data/churn.csv
Running: python train.py --data-path data/churn.csv ...
[INFO] Data loaded. Shape: (5000, 7)
[INFO] Data validation passed.
[INFO] Accuracy: 0.924
[INFO] Model saved: models/model.pkl
✓ Local training complete!
```

**Verify in MLflow:**
Open http://localhost:5000 → churn-sagemaker experiment → see the run

---

## Step 2 — Upload Training Data to S3

```bash
python step2_upload_to_s3.py
```

**What it does:**
Uploads `data/churn.csv` to `s3://your-bucket/data/churn.csv`

**Expected output:**
```
Uploading to S3...
✓ Upload complete!
✓ File exists in S3
  Size: 0.18 MB
```

**Verify in console:**
AWS Console → S3 → your-bucket → data/ → churn.csv

---



## Step 3 — Submit SageMaker Training Job

```bash
python step3_submit_training_job.py
```

**What it does:**
Creates SageMaker Estimator and submits training job. Blocks until complete.

**Timeline:**
- ~2 min: Provisioning EC2 instance
- ~1 min: Pulling container image from ECR
- ~1 min: Downloading data from S3
- ~30 sec: Training (our dataset is small)
- ~30 sec: Uploading model artifact to S3
- **Total: ~5-8 minutes**

**Watch live:**
```
AWS Console → SageMaker → Training Jobs → your job
Click "View logs" → CloudWatch → see your train.py output streaming
```

**Expected terminal output:**
```
Submitting training job to SageMaker...
[SageMaker logs streaming...]
[INFO] Data loaded. Shape: (5000, 7)
[INFO] Accuracy: 0.924
[INFO] Model saved: /opt/ml/model/model.pkl

Job complete!
Job name: churn-training-20240115-143022
Model artifact: s3://your-bucket/model-artifacts/.../output/model.tar.gz
Training time: 187 seconds
Estimated cost: ~$0.02
```

**SAVE the model artifact S3 path — you need it in Lecture 10**

---

## Step 4 — Verify Model Artifact in S3

```bash
python step4_verify_artifact.py
```

**What it does:**
- Finds `model.tar.gz` in S3
- Downloads and extracts it
- Loads `model.pkl` and runs a test prediction
- Shows metrics from `metrics.json`

**Expected output:**
```
Found 1 model artifact(s).
✓ Downloaded and extracted 2 files: model.pkl, metrics.json
✓ Model loaded: GradientBoostingClassifier
Test prediction: NO CHURN (probability=0.142)
✓ Model is working correctly

accuracy   : 0.924
f1_score   : 0.908
roc_auc    : 0.961
```

---


## AWS Cost Estimate for This Demo

| Resource | Duration | Cost |
|---|---|---|
| ml.m5.xlarge (spot) | ~3 min training | ~$0.002 |
| S3 storage (5MB total) | 1 month | ~$0.0001 |
| ECR storage (900MB) | 1 month | ~$0.09 |
| Data transfer | Negligible | ~$0.00 |
| **Total** | | **~$0.10** |

Well within the AWS Free Tier for new accounts.

---

## What You Have After This Lecture

```
S3:
  s3://your-bucket/data/churn.csv              ← training data
  s3://your-bucket/model-artifacts/             ← model artifact
    churn-training-[timestamp]/
      output/
        model.tar.gz                            ← model.pkl + metrics.json


MLflow (local):
  churn-sagemaker experiment with training run logged
```

**In Lecture 10:** register the model artifact → deploy to endpoint → call predictions
