"""
train.py
════════════════════════════════════════════════════════
Lecture 9 — Production Training Script

This script works in TWO modes:
  1. Local mode: python train.py --data-path data/churn.csv
  2. SageMaker mode: called by SageMaker, reads from /opt/ml/

Key design principles:
  - No hardcoded values — everything via argparse
  - MLflow tracking of all params, metrics, artifacts
  - Reads from SageMaker paths OR local paths
  - Exits with code 0 on success, non-zero on failure
  - Uses logging, not print statements
════════════════════════════════════════════════════════
"""

import os
import sys
import json
import pickle
import logging
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score
)

# ── Logging setup ─────────────────────────────────────────
# Use logging not print — SageMaker captures logging to CloudWatch
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════
# PART 1 — ARGUMENT PARSING
# Every value is configurable. No hardcoded defaults
# except sensible fallbacks.
# ════════════════════════════════════════════════════════
def parse_args():
    """Parse arguments from CLI or SageMaker hyperparameters."""
    parser = argparse.ArgumentParser(description="Churn Model Training Script")

    parser.add_argument(
        "--data-path",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "data"),
    )

    parser.add_argument(
        "--output-path",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "models"),
    )

    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", ""),
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="churn-sagemaker",
    )

    
    args, _ = parser.parse_known_args()
    return args

# ════════════════════════════════════════════════════════
# PART 2 — DATA LOADING
# Handles both local CSV and SageMaker's /opt/ml/ path
# ════════════════════════════════════════════════════════
def load_data(data_path: str) -> pd.DataFrame:
    """
    Load churn data from a file or directory.
    SageMaker passes a directory path — we find the CSV inside.
    Local mode passes a direct file path.
    """
    logger.info(f"Loading data from: {data_path}")

    # If path is a directory, find CSV inside
    if os.path.isdir(data_path):
        csv_files = [f for f in os.listdir(data_path) if f.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in {data_path}")
        data_path = os.path.join(data_path, csv_files[0])
        logger.info(f"Found CSV file: {data_path}")

    df = pd.read_csv(data_path)
    logger.info(f"Data loaded. Shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Churn rate: {df['churned'].mean():.3f}")
    return df


# ════════════════════════════════════════════════════════
# PART 3 — DATA VALIDATION
# Catches bad data before training starts
# ════════════════════════════════════════════════════════
def validate_data(df: pd.DataFrame) -> None:
    """Basic data validation — stops pipeline if data is bad."""
    logger.info("Validating data...")

    required_cols = ["age", "tenure_months", "monthly_charge",
                     "num_products", "support_calls", "has_contract", "churned"]

    # Check required columns exist
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Check for nulls in required columns
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        raise ValueError(f"Null values found:\n{null_counts[null_counts > 0]}")

    # Check class balance (not more than 95% one class)
    churn_rate = df["churned"].mean()
    if churn_rate < 0.05 or churn_rate > 0.95:
        raise ValueError(
            f"Extreme class imbalance: churn_rate={churn_rate:.3f}. "
            f"Check your data."
        )

    # Check row count
    if len(df) < 100:
        raise ValueError(f"Too few rows: {len(df)}. Need at least 100.")

    logger.info(f"Data validation passed. {len(df)} rows, churn rate={churn_rate:.3f}")


# ════════════════════════════════════════════════════════
# PART 4 — FEATURE ENGINEERING
# Same transformations as the serving API
# Compute once here — store in feature store or apply
# identical logic in serving (zero training-serving skew)
# ════════════════════════════════════════════════════════
def engineer_features(df: pd.DataFrame) -> tuple:
    """Apply feature engineering. Returns X, y."""
    logger.info("Engineering features...")

    # Derived features — must match Lecture 5 Feast definitions
    df = df.copy()
    df["tenure_ratio"]        = (df["tenure_months"] / df["age"].clip(1)).round(4)
    df["charge_per_product"]  = (df["monthly_charge"] / df["num_products"].clip(1)).round(4)
    df["support_call_rate"]   = (df["support_calls"] / df["tenure_months"].clip(1)).round(4)
    df["support_calls_clipped"] = df["support_calls"].clip(0, 8)

    feature_cols = [
        "age", "tenure_months", "monthly_charge",
        "num_products", "has_contract",
        "tenure_ratio", "charge_per_product",
        "support_call_rate", "support_calls_clipped",
    ]

    X = df[feature_cols]
    y = df["churned"]

    logger.info(f"Features: {feature_cols}")
    logger.info(f"X shape: {X.shape}, y shape: {y.shape}")

    return X, y


# ════════════════════════════════════════════════════════
# PART 5 — MODEL TRAINING + EVALUATION
# ════════════════════════════════════════════════════════
def train_and_evaluate(X, y, args) -> tuple:
    """Train GradientBoostingClassifier, return model + metrics."""
    logger.info("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    logger.info("Training GradientBoostingClassifier...")
    model = GradientBoostingClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
    )
    model.fit(X_train, y_train)
    logger.info("Training complete.")

    logger.info("Evaluating model...")
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(float(accuracy_score(y_test, preds)),   4),
        "f1_score":  round(float(f1_score(y_test, preds)),         4),
        "precision": round(float(precision_score(y_test, preds)),  4),
        "recall":    round(float(recall_score(y_test, preds)),     4),
        "roc_auc":   round(float(roc_auc_score(y_test, proba)),    4),
        "train_rows": int(len(X_train)),
        "test_rows":  int(len(X_test)),
    }

    logger.info(f"Metrics: {metrics}")
    return model, metrics


# ════════════════════════════════════════════════════════
# PART 6 — SAVE MODEL
# Save to output path — SageMaker uploads this to S3
# ════════════════════════════════════════════════════════
def save_model(model, output_path: str, metrics: dict) -> str:
    """Save model and metrics to output_path."""
    os.makedirs(output_path, exist_ok=True)

    # Save model pickle
    model_file = os.path.join(output_path, "model.pkl")
    with open(model_file, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved: {model_file}")

    # Save metrics JSON alongside model
    metrics_file = os.path.join(output_path, "metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved: {metrics_file}")

    return model_file


# ════════════════════════════════════════════════════════
# MAIN — The entry point
# ════════════════════════════════════════════════════════
def main():
    args = parse_args()
    logger.info("=" * 60)
    logger.info("Churn Model Training — Lecture 9")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info(f"Args: {vars(args)}")
    logger.info("=" * 60)

    # ── MLflow setup ───────────────────────────────────
    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
        logger.info(f"MLflow URI: {args.mlflow_tracking_uri}")
    else:
        logger.info("MLflow: using local mlruns/")

    mlflow.set_experiment(args.experiment_name)

    # ── Training pipeline ──────────────────────────────
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run ID: {run_id}")

        # Log all hyperparameters
        mlflow.log_params({
            "n_estimators":  args.n_estimators,
            "max_depth":     args.max_depth,
            "learning_rate": args.learning_rate,
            "test_size":     args.test_size,
            "random_state":  args.random_state,
        })
        mlflow.set_tag("training_mode",
                       "sagemaker" if "SM_CHANNEL_TRAIN" in os.environ else "local")

        # Step 1: Load and validate data
        df = load_data(args.data_path)
        validate_data(df)

        # Step 2: Feature engineering
        X, y = engineer_features(df)

        # Step 3: Train and evaluate
        model, metrics = train_and_evaluate(X, y, args)

        # Step 4: Log metrics to MLflow
        mlflow.log_metrics(metrics)
        logger.info(f"Accuracy: {metrics['accuracy']}")
        logger.info(f"F1 Score: {metrics['f1_score']}")
        logger.info(f"ROC AUC:  {metrics['roc_auc']}")

        # Step 5: Save model
        model_file = save_model(model, args.output_path, metrics)

        # Log model artifact to MLflow
        mlflow.log_artifact(model_file, artifact_path="model")
        mlflow.log_artifact(
            os.path.join(args.output_path, "metrics.json"),
            artifact_path="metrics"
        )

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"MLflow run: {run_id}")
    logger.info(f"Model saved to: {args.output_path}")
    logger.info("=" * 60)

    # Exit code 0 = success (SageMaker checks this)
    sys.exit(0)


if __name__ == "__main__":
    main()
