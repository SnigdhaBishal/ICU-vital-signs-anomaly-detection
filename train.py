"""
train.py
--------
Training entrypoint for the ICU Vital Signs Anomaly Detection pipeline.

What this script does
---------------------
1. Loads training data from data/train_vitals.csv
2. Preprocesses: cleans invalid readings, flags missingness, imputes
3. Engineers features (80+ clinical + time-series features)
4. Fits the AnomalyEnsemble (Isolation Forest + LOF + Mahalanobis +
   Clinical Rules + Rolling Extreme)
5. Saves fitted models to outputs/models/ for use by predict.py

Usage
-----
    python train.py
    python train.py --train-path path/to/train_vitals.csv
    python train.py --verbose

The saved model artifacts are then consumed by predict.py to generate
the competition submission without re-training.
"""

import argparse
import os
import pickle
import time

import pandas as pd

from src.config import TRAIN_PATH, MODEL_SAVE_PATH
from src.preprocessing import preprocess
from src.features import engineer_features
from src.models import AnomalyEnsemble


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ICU Anomaly Detection models"
    )
    parser.add_argument(
        "--train-path",
        default=TRAIN_PATH,
        help=f"Path to training CSV (default: {TRAIN_PATH})",
    )
    parser.add_argument(
        "--model-dir",
        default=MODEL_SAVE_PATH,
        help=f"Directory to save fitted models (default: {MODEL_SAVE_PATH})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed progress (default: True)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    print("=" * 70)
    print("  ICU VITAL SIGNS ANOMALY DETECTION — TRAINING")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load
    # ------------------------------------------------------------------
    print(f"\n[1/4] Loading training data from: {args.train_path}")
    if not os.path.exists(args.train_path):
        raise FileNotFoundError(
            f"Training file not found: {args.train_path}\n"
            "Place train_vitals.csv in the data/ directory."
        )

    train_raw = pd.read_csv(args.train_path)
    print(f"  Loaded: {train_raw.shape[0]:,} rows, "
          f"{train_raw['case_id'].nunique()} patients")

    # ------------------------------------------------------------------
    # 2. Preprocess
    # ------------------------------------------------------------------
    print("\n[2/4] Preprocessing...")
    train_clean = preprocess(train_raw, verbose=args.verbose)

    # ------------------------------------------------------------------
    # 3. Feature Engineering
    # ------------------------------------------------------------------
    print("\n[3/4] Engineering features...")
    train_feat = engineer_features(train_clean)
    print(f"  Feature matrix: {train_feat.shape[0]:,} rows × "
          f"{train_feat.shape[1]} columns")

    # ------------------------------------------------------------------
    # 4. Fit Ensemble
    # ------------------------------------------------------------------
    print("\n[4/4] Fitting anomaly detection ensemble...")
    ensemble = AnomalyEnsemble()
    ensemble.fit(train_feat)

    # ------------------------------------------------------------------
    # 5. Save Models
    # ------------------------------------------------------------------
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "ensemble.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(ensemble, f)

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  Training complete in {elapsed:.1f}s")
    print(f"  Model saved to: {model_path}")
    print(f"  Next step: python predict.py")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
