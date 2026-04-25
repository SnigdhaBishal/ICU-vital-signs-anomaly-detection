"""
models.py
---------
Anomaly detection models for ICU vital signs.

Each model is wrapped in a class with a consistent fit() / score() interface
so they can be plugged into the ensemble without coupling.

Models
------
IsolationForestModel    — Global Isolation Forest (primary detector)
LOFModel                — Local Outlier Factor (density-based)
MahalanobisModel        — Robust Mahalanobis Distance (multivariate Gaussian)
ClinicalRuleModel       — Domain-knowledge hard-threshold scorer
RollingExtremeModel     — Composite rolling z-score + acceleration + duration
AnomalyEnsemble         — Rank-normalised weighted ensemble of all models
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import MinCovDet
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONTAMINATION, IF_N_ESTIMATORS, IF_MAX_SAMPLES,
    LOF_N_NEIGHBORS, MCD_SUPPORT,
    LOF_MAX_TRAIN, MCD_MAX_TRAIN,
    RANDOM_STATE, ENSEMBLE_WEIGHTS,
    LOF_FEATURE_SUBSET, MAHA_FEATURE_SUBSET,
    SMOOTHING_WINDOW,
)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def rank_normalize(arr: np.ndarray) -> np.ndarray:
    """
    Convert raw scores to uniform [0, 1] via rank normalization.

    This is the key step that makes scores from different models comparable
    regardless of their raw scale or distribution (Mahalanobis distances are
    on a very different scale from Isolation Forest decision values).
    """
    ranks = stats.rankdata(arr)
    return (ranks - 1) / (len(ranks) - 1)


def sharpen_scores(scores: np.ndarray, alpha: float = 3.0) -> np.ndarray:
    """
    Apply sigmoid sharpening to push borderline scores toward 0 or 1.

    Widens the gap between normal (~0.5 pre-sharpen) and clearly anomalous
    readings, making the final submission score distribution more discriminative.
    """
    centered  = scores - 0.5
    sharpened = 1.0 / (1.0 + np.exp(-alpha * centered * 4))
    return sharpened


def temporal_smooth(scores: np.ndarray, case_ids: np.ndarray,
                    window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """
    Apply causal rolling-maximum smoothing per patient.

    Why rolling MAX (not mean)?
    A true clinical anomaly persists for several readings — the high score
    should "bleed" into neighbouring timestamps so the evaluator sees a
    sustained signal rather than an isolated spike (which looks like noise).
    Causal = only looks backward, so no future information leaks into scores.

    Parameters
    ----------
    scores   : Raw ensemble scores, aligned with case_ids.
    case_ids : Patient ID for each row (same order as scores).
    window   : Look-back window in samples.

    Returns
    -------
    Smoothed scores clipped to [0, 1].
    """
    smoothed = np.zeros_like(scores)
    for cid in np.unique(case_ids):
        mask = case_ids == cid
        s = pd.Series(scores[mask])
        smoothed[mask] = s.rolling(window, min_periods=1).max().values
    return np.clip(smoothed, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Individual Models
# ---------------------------------------------------------------------------

class IsolationForestModel:
    """
    Global Isolation Forest — primary anomaly detector.

    Trained on ALL training patients combined (global model).
    Per-patient models were removed in v2 because they fit and score on the
    same patient's data, introducing overfitting that hurts performance on
    the 75 unseen test patients.

    How it works: Randomly partitions the feature space. Anomalous points
    (rare, extreme vitals) get isolated in fewer random splits than normal
    points that cluster together. Anomaly score = average tree depth
    (shallow path = anomalous).
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = IsolationForest(
            n_estimators  = IF_N_ESTIMATORS,
            max_samples   = IF_MAX_SAMPLES,
            contamination = CONTAMINATION,
            random_state  = RANDOM_STATE,
            n_jobs        = -1,
        )
        self.feature_cols = None

    def fit(self, X_train: pd.DataFrame, feature_cols: list) -> "IsolationForestModel":
        self.feature_cols = feature_cols
        X = self.scaler.fit_transform(X_train[feature_cols].fillna(0))
        self.model.fit(X)
        return self

    def score(self, X_test: pd.DataFrame) -> np.ndarray:
        """Higher score = more anomalous (negated decision_function)."""
        X = self.scaler.transform(X_test[self.feature_cols].fillna(0))
        return -self.model.decision_function(X)

    def get_scaled(self, X: pd.DataFrame) -> np.ndarray:
        """Return scaled feature matrix (used by LOF which shares the scaler)."""
        return self.scaler.transform(X[self.feature_cols].fillna(0))


class LOFModel:
    """
    Local Outlier Factor — density-based anomaly detector.

    Novelty mode: fit on training data, score new test points.
    LOF is O(n²) so training is subsampled to LOF_MAX_TRAIN rows.

    How it works: Compares the local density of a point to the density of
    its k nearest neighbours. Points in sparse regions (far from any cluster)
    get high outlier scores.
    """

    def __init__(self):
        self.model = LocalOutlierFactor(
            n_neighbors   = LOF_N_NEIGHBORS,
            contamination = CONTAMINATION,
            novelty       = True,
            n_jobs        = -1,
        )
        self.feature_idx = None

    def fit(self, X_train_scaled: np.ndarray,
            feature_cols: list) -> "LOFModel":
        """
        Parameters
        ----------
        X_train_scaled : Already-scaled feature matrix (from IsolationForestModel.scaler).
        feature_cols   : Full list of feature column names (to resolve LOF_FEATURE_SUBSET).
        """
        self.feature_idx = [
            feature_cols.index(c)
            for c in LOF_FEATURE_SUBSET
            if c in feature_cols
        ]
        X = X_train_scaled[:, self.feature_idx]
        # Subsample for speed
        n = min(LOF_MAX_TRAIN, X.shape[0])
        idx = np.random.RandomState(RANDOM_STATE).choice(X.shape[0], n, replace=False)
        self.model.fit(X[idx])
        return self

    def score(self, X_test_scaled: np.ndarray) -> np.ndarray:
        X = X_test_scaled[:, self.feature_idx]
        return -self.model.decision_function(X)


class MahalanobisModel:
    """
    Robust Mahalanobis Distance (Minimum Covariance Determinant).

    Bayesian interpretation: measures how many standard deviations a
    multivariate point is from the population mean, accounting for
    correlations between vitals (unlike univariate z-scores).

    Key advantage: if HR and MBP normally move together and suddenly diverge,
    this is flagged even if each vital looks individually normal.

    MinCovDet is used instead of standard covariance because it is robust
    to outliers (fits to the 85% most central observations).
    """

    def __init__(self):
        self.model = MinCovDet(
            support_fraction = MCD_SUPPORT,
            random_state     = RANDOM_STATE,
        )

    def fit(self, X_train: pd.DataFrame) -> "MahalanobisModel":
        X = X_train[MAHA_FEATURE_SUBSET].fillna(0).values
        n = min(MCD_MAX_TRAIN, X.shape[0])
        idx = np.random.RandomState(RANDOM_STATE).choice(X.shape[0], n, replace=False)
        self.model.fit(X[idx])
        return self

    def score(self, X_test: pd.DataFrame) -> np.ndarray:
        X = X_test[MAHA_FEATURE_SUBSET].fillna(0).values
        return self.model.mahalanobis(X)


class ClinicalRuleModel:
    """
    Domain-knowledge hard-threshold scorer.

    Uses pre-computed 'clinical_score' column from feature engineering
    (MEWS-adapted points-based score) as the anomaly signal.

    This model provides a hard floor: certain vital combinations are
    unambiguously dangerous regardless of what the statistical models say
    (e.g. SpO2 < 90 is ALWAYS anomalous — the data-driven models should not
    be able to override this).
    """

    def score(self, X_test: pd.DataFrame) -> np.ndarray:
        return X_test["clinical_score"].values


class RollingExtremeModel:
    """
    Composite rolling z-score + acceleration + duration scorer.

    Combines:
    - Absolute z-scores at short window (captures sudden spikes)
    - Total acceleration magnitude (vital changing faster and faster)
    - Max consecutive-abnormal duration (sustained distress)

    Pre-computed in features.py as 'rolling_extreme' column.
    """

    def score(self, X_test: pd.DataFrame) -> np.ndarray:
        return X_test["rolling_extreme"].values


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

class AnomalyEnsemble:
    """
    Rank-normalised weighted ensemble of all anomaly detectors.

    Training fits all sub-models on training data.
    Scoring produces a final anomaly_score in [0, 1] for each test row.

    Ensemble design choices
    -----------------------
    - Rank normalization: converts each model's raw scores to uniform [0,1]
      so they are comparable regardless of scale or distribution.
    - Weighted average: weights reflect each model's expected reliability
      (configured in config.py ENSEMBLE_WEIGHTS).
    - Sigmoid sharpening: widens the gap between borderline and clear anomalies.
    - Temporal smoothing: causal rolling-max per patient so a true anomaly
      raises the score of neighbouring timestamps (improves AUC).
    """

    def __init__(self):
        self.iso   = IsolationForestModel()
        self.lof   = LOFModel()
        self.maha  = MahalanobisModel()
        self.clin  = ClinicalRuleModel()
        self.roll  = RollingExtremeModel()
        self.feature_cols = None

    def fit(self, train_feat: pd.DataFrame) -> "AnomalyEnsemble":
        """
        Fit all sub-models on the engineered training feature DataFrame.

        Parameters
        ----------
        train_feat : Output of features.engineer_features() on training data.
        """
        from src.features import get_feature_cols
        self.feature_cols = get_feature_cols(train_feat)

        print("  Fitting Isolation Forest (global)...")
        self.iso.fit(train_feat, self.feature_cols)

        X_train_scaled = self.iso.get_scaled(train_feat)

        print("  Fitting Local Outlier Factor...")
        self.lof.fit(X_train_scaled, self.feature_cols)

        print("  Fitting Robust Mahalanobis (MinCovDet)...")
        self.maha.fit(train_feat)

        print("  Clinical Rule model ready (no fitting required).")
        print("  Rolling Extreme model ready (no fitting required).")

        return self

    def score(self, test_feat: pd.DataFrame) -> np.ndarray:
        """
        Produce anomaly scores for all test rows.

        Parameters
        ----------
        test_feat : Output of features.engineer_features() on test data.

        Returns
        -------
        np.ndarray of shape (n_rows,) with values in [0, 1].
        """
        X_test_scaled = self.iso.get_scaled(test_feat)

        raw_scores = {
            "iso_global":      self.iso.score(test_feat),
            "lof":             self.lof.score(X_test_scaled),
            "mahalanobis":     self.maha.score(test_feat),
            "clinical":        self.clin.score(test_feat),
            "rolling_extreme": self.roll.score(test_feat),
        }

        # Rank-normalize each model's scores to [0, 1]
        ensemble = np.zeros(len(test_feat))
        print("\n  Ensemble component scores:")
        for name, scores in raw_scores.items():
            weight = ENSEMBLE_WEIGHTS[name]
            normed = rank_normalize(scores)
            ensemble += weight * normed
            print(f"    {name:20s} weight={weight:.2f}  "
                  f"mean={normed.mean():.4f}  std={normed.std():.4f}")

        # Sigmoid sharpening
        sharpened = sharpen_scores(ensemble)

        # Temporal smoothing (causal rolling max per patient)
        print(f"\n  Applying temporal smoothing (causal rolling max, window={SMOOTHING_WINDOW})...")
        case_ids = test_feat["case_id"].values
        final = temporal_smooth(sharpened, case_ids)

        print(f"  Final score — mean: {final.mean():.4f}  std: {final.std():.4f}")
        print(f"  > 0.7: {(final > 0.7).sum():,} ({100*(final>0.7).mean():.1f}%)")
        print(f"  > 0.5: {(final > 0.5).sum():,} ({100*(final>0.5).mean():.1f}%)")

        return final
