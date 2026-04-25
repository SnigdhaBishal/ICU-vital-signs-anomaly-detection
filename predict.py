"""
predict.py
----------
Inference entrypoint — generates the competition submission CSV.

What this script does
---------------------
1. Loads the fitted ensemble from outputs/models/ensemble.pkl
   (produced by train.py — run that first!)
2. Loads test data from data/test_vitals.csv
3. Preprocesses and engineers features (same pipeline as training)
4. Scores every test row with the ensemble
5. Validates and writes submission CSV to outputs/submission.csv

Usage
-----
    # First train:
    python train.py

    # Then predict:
    python predict.py
    python predict.py --test-path path/to/test_vitals.csv
    python predict.py --output-path my_submission.csv
"""

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd

from src.config import TEST_PATH, OUTPUT_DIR, SUBMISSION_FILENAME, MODEL_SAVE_PATH
from src.preprocessing import preprocess
from src.features import engineer_features


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate anomaly score submission for ICU vitals"
    )
    parser.add_argument(
        "--test-path",
        default=TEST_PATH,
        help=f"Path to test CSV (default: {TEST_PATH})",
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join(MODEL_SAVE_PATH, "ensemble.pkl"),
        help="Path to saved ensemble model (default: outputs/models/ensemble.pkl)",
    )
    parser.add_argument(
        "--output-path",
        default=os.path.join(OUTPUT_DIR, SUBMISSION_FILENAME),
        help=f"Path for output submission CSV (default: {OUTPUT_DIR}{SUBMISSION_FILENAME})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
    )
    return parser.parse_args()


def validate_submission(submission: pd.DataFrame, test_original: pd.DataFrame):
    """
    Validate the submission DataFrame matches competition requirements:
    - Exactly 3 columns: case_id, time_sec, anomaly_score
    - Same number of rows as test_vitals.csv
    - anomaly_score strictly in [0, 1]
    - No missing values
    """
    errors = []

    expected_cols = {"case_id", "time_sec", "anomaly_score"}
    if set(submission.columns) != expected_cols:
        errors.append(f"Wrong columns: {submission.columns.tolist()}")

    if len(submission) != len(test_original):
        errors.append(
            f"Row count mismatch: submission has {len(submission):,}, "
            f"expected {len(test_original):,}"
        )

    if submission["anomaly_score"].isna().any():
        errors.append("NaN values found in anomaly_score")

    if not submission["anomaly_score"].between(0, 1).all():
        out_of_range = (~submission["anomaly_score"].between(0, 1)).sum()
        errors.append(f"{out_of_range} scores outside [0, 1]")

    if errors:
        raise ValueError("Submission validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    print("  Validation passed ✓")


def main():
    args = parse_args()
    t0 = time.time()

    print("=" * 70)
    print("  ICU VITAL SIGNS ANOMALY DETECTION — PREDICTION")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    print(f"\n[1/5] Loading model from: {args.model_path}")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(
            f"Model not found: {args.model_path}\n"
            "Run `python train.py` first to fit and save the model."
        )
    with open(args.model_path, "rb") as f:
        ensemble = pickle.load(f)
    print("  Model loaded.")

    # ------------------------------------------------------------------
    # 2. Load test data
    # ------------------------------------------------------------------
    print(f"\n[2/5] Loading test data from: {args.test_path}")
    if not os.path.exists(args.test_path):
        raise FileNotFoundError(
            f"Test file not found: {args.test_path}\n"
            "Place test_vitals.csv in the data/ directory."
        )
    test_raw = pd.read_csv(args.test_path)
    print(f"  Loaded: {test_raw.shape[0]:,} rows, "
          f"{test_raw['case_id'].nunique()} patients")

    # ------------------------------------------------------------------
    # 3. Preprocess
    # ------------------------------------------------------------------
    print("\n[3/5] Preprocessing test data...")
    test_clean = preprocess(test_raw, verbose=args.verbose)

    # ------------------------------------------------------------------
    # 4. Feature Engineering
    # ------------------------------------------------------------------
    print("\n[4/5] Engineering features...")
    test_feat = engineer_features(test_clean)
    print(f"  Feature matrix: {test_feat.shape[0]:,} rows × "
          f"{test_feat.shape[1]} columns")

    # ------------------------------------------------------------------
    # 5. Score + Submission
    # ------------------------------------------------------------------
    print("\n[5/5] Scoring with ensemble...")
    anomaly_scores = ensemble.score(test_feat)

    submission = pd.DataFrame({
        "case_id":       test_raw["case_id"].values,
        "time_sec":      test_raw["time_sec"].values,
        "anomaly_score": np.round(anomaly_scores, 6),
    })

    print("\n  Validating submission format...")
    validate_submission(submission, test_raw)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    submission.to_csv(args.output_path, index=False)

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  Submission saved to: {args.output_path}")
    print(f"  Total rows: {len(submission):,}")
    print(f"  Score range: [{submission['anomaly_score'].min():.4f}, "
          f"{submission['anomaly_score'].max():.4f}]")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"\n  Sample output:")
    print(submission.head(5).to_string(index=False))
    print(f"\n  Upload {args.output_path} to the leaderboard. Good luck!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
