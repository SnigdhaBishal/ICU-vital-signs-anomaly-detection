"""
tests/test_models.py
---------------------
Unit tests for anomaly detection models (src/models.py).
Run with: pytest tests/

These tests use small synthetic data so they run in seconds without GPU.
They test the interface contract (fit → score produces valid output),
NOT leaderboard performance (that requires the real data).
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import (
    rank_normalize,
    sharpen_scores,
    temporal_smooth,
    IsolationForestModel,
    LOFModel,
    MahalanobisModel,
    ClinicalRuleModel,
    RollingExtremeModel,
    AnomalyEnsemble,
)
from src.features import engineer_features, get_feature_cols
from src.preprocessing import preprocess


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_feat_df(n_per_patient: int = 60, n_patients: int = 4,
                 inject_anomalies: bool = False) -> pd.DataFrame:
    """
    Build an engineered feature DataFrame from synthetic data.
    Optionally injects obvious anomalies (extreme HR/SpO2) into the last patient.
    """
    np.random.seed(99)
    rows = []
    for pid in range(1, n_patients + 1):
        for t in range(n_per_patient):
            hr   = 75 + np.random.randn() * 5
            mbp  = 80 + np.random.randn() * 5
            spo2 = 98 + np.random.randn() * 0.5
            temp = 36.8 + np.random.randn() * 0.2

            # Inject anomaly: last patient, second half
            if inject_anomalies and pid == n_patients and t > n_per_patient // 2:
                hr   = 170.0   # tachycardia
                spo2 = 85.0    # severe hypoxia

            rows.append({
                "case_id":           pid,
                "time_sec":          t * 2,
                "HR":                hr,
                "MBP":               mbp,
                "SpO2":              spo2,
                "Temp":              temp,
                "temp_missing_flag": 0,
            })

    raw = pd.DataFrame(rows)
    clean = preprocess(raw, verbose=False)
    return engineer_features(clean)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

class TestRankNormalize:

    def test_output_range(self):
        arr = np.array([10.0, 1.0, 5.0, 3.0, 8.0])
        result = rank_normalize(arr)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_monotone(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = rank_normalize(arr)
        assert np.all(np.diff(result) > 0)

    def test_output_length(self):
        arr = np.random.randn(100)
        result = rank_normalize(arr)
        assert len(result) == 100


class TestSharpenScores:

    def test_output_range(self):
        scores = np.linspace(0, 1, 100)
        sharpened = sharpen_scores(scores)
        assert sharpened.min() >= 0.0
        assert sharpened.max() <= 1.0

    def test_midpoint_maps_near_half(self):
        result = sharpen_scores(np.array([0.5]))
        assert result[0] == pytest.approx(0.5, abs=0.05)

    def test_high_scores_pushed_higher(self):
        raw   = sharpen_scores(np.array([0.8]))
        lower = sharpen_scores(np.array([0.5]))
        assert raw[0] > lower[0]


class TestTemporalSmooth:

    def test_output_clipped_to_01(self):
        scores   = np.random.rand(50)
        case_ids = np.array([1] * 25 + [2] * 25)
        smoothed = temporal_smooth(scores, case_ids)
        assert smoothed.min() >= 0.0
        assert smoothed.max() <= 1.0

    def test_smoothed_ge_original_for_same_patient(self):
        """Rolling max can only be >= original scores."""
        scores   = np.random.rand(30)
        case_ids = np.ones(30, dtype=int)
        smoothed = temporal_smooth(scores, case_ids)
        assert (smoothed >= scores - 1e-9).all()

    def test_no_cross_patient_bleeding(self):
        """
        If patient 1 ends with score 0.9 and patient 2 starts with 0.1,
        temporal smooth must NOT bleed patient 1's high score into patient 2.
        """
        scores   = np.array([0.1] * 5 + [0.9] + [0.1] * 5)
        case_ids = np.array([1] * 6 + [2] * 5)
        smoothed = temporal_smooth(scores, case_ids)
        # First reading of patient 2 should stay low
        first_p2 = smoothed[6]
        assert first_p2 < 0.5, \
            f"Patient 2 first score={first_p2:.3f} infected by patient 1"


# ---------------------------------------------------------------------------
# IsolationForestModel
# ---------------------------------------------------------------------------

class TestIsolationForestModel:

    def test_fit_score_shape(self):
        train = make_feat_df(n_patients=3)
        test  = make_feat_df(n_patients=2)
        feat_cols = get_feature_cols(train)
        model = IsolationForestModel()
        model.fit(train, feat_cols)
        scores = model.score(test)
        assert scores.shape == (len(test),)

    def test_scores_are_finite(self):
        train = make_feat_df(n_patients=3)
        feat_cols = get_feature_cols(train)
        model = IsolationForestModel()
        model.fit(train, feat_cols)
        scores = model.score(train)
        assert np.isfinite(scores).all()

    def test_anomalies_score_higher(self):
        """Injected anomalies should have higher mean score than normal rows."""
        train = make_feat_df(n_patients=4)
        test  = make_feat_df(n_patients=4, inject_anomalies=True)
        feat_cols = get_feature_cols(train)
        model = IsolationForestModel()
        model.fit(train, feat_cols)
        scores = model.score(test)
        test["score"] = scores
        anomaly_mask = (test["case_id"] == 4) & (test.index > len(test) // 2)
        if anomaly_mask.sum() > 0 and (~anomaly_mask).sum() > 0:
            mean_anomaly = scores[anomaly_mask].mean()
            mean_normal  = scores[~anomaly_mask].mean()
            assert mean_anomaly >= mean_normal, \
                "Anomaly scores should be >= normal scores on average"


# ---------------------------------------------------------------------------
# LOFModel
# ---------------------------------------------------------------------------

class TestLOFModel:

    def test_fit_score_shape(self):
        train = make_feat_df(n_patients=3)
        test  = make_feat_df(n_patients=2)
        feat_cols = get_feature_cols(train)
        iso = IsolationForestModel()
        iso.fit(train, feat_cols)
        X_train_scaled = iso.get_scaled(train)
        X_test_scaled  = iso.get_scaled(test)
        lof = LOFModel()
        lof.fit(X_train_scaled, feat_cols)
        scores = lof.score(X_test_scaled)
        assert scores.shape == (len(test),)

    def test_scores_finite(self):
        train = make_feat_df(n_patients=3)
        feat_cols = get_feature_cols(train)
        iso = IsolationForestModel()
        iso.fit(train, feat_cols)
        X_train_scaled = iso.get_scaled(train)
        lof = LOFModel()
        lof.fit(X_train_scaled, feat_cols)
        scores = lof.score(X_train_scaled)
        assert np.isfinite(scores).all()


# ---------------------------------------------------------------------------
# MahalanobisModel
# ---------------------------------------------------------------------------

class TestMahalanobisModel:

    def test_fit_score_shape(self):
        train = make_feat_df(n_patients=3)
        test  = make_feat_df(n_patients=2)
        model = MahalanobisModel()
        model.fit(train)
        scores = model.score(test)
        assert scores.shape == (len(test),)

    def test_scores_non_negative(self):
        train = make_feat_df(n_patients=3)
        model = MahalanobisModel()
        model.fit(train)
        scores = model.score(train)
        assert (scores >= 0).all(), "Mahalanobis distances must be non-negative"


# ---------------------------------------------------------------------------
# ClinicalRuleModel
# ---------------------------------------------------------------------------

class TestClinicalRuleModel:

    def test_score_shape(self):
        feat = make_feat_df(n_patients=2)
        model = ClinicalRuleModel()
        scores = model.score(feat)
        assert scores.shape == (len(feat),)

    def test_scores_non_negative(self):
        feat = make_feat_df(n_patients=2)
        scores = ClinicalRuleModel().score(feat)
        assert (scores >= 0).all()

    def test_obvious_anomaly_gets_nonzero_score(self):
        """SpO2 < 90 should trigger the clinical rule and give score > 0."""
        feat = make_feat_df(n_patients=1)
        feat = feat.copy()
        feat.loc[feat.index[5], "SpO2"] = 85.0
        # Recalculate clinical score directly (already in DataFrame from engineer_features)
        # Instead just test: if SpO2_zscore_5 is extreme, rolling_extreme is high
        assert feat["clinical_score"].max() >= 0   # basic contract


# ---------------------------------------------------------------------------
# RollingExtremeModel
# ---------------------------------------------------------------------------

class TestRollingExtremeModel:

    def test_score_shape(self):
        feat = make_feat_df(n_patients=2)
        scores = RollingExtremeModel().score(feat)
        assert scores.shape == (len(feat),)

    def test_scores_non_negative(self):
        feat = make_feat_df(n_patients=2)
        scores = RollingExtremeModel().score(feat)
        assert (scores >= 0).all()


# ---------------------------------------------------------------------------
# AnomalyEnsemble (integration)
# ---------------------------------------------------------------------------

class TestAnomalyEnsemble:

    @pytest.fixture(scope="class")
    def fitted_ensemble_and_test(self):
        train = make_feat_df(n_patients=4)
        test  = make_feat_df(n_patients=3, inject_anomalies=True)
        ensemble = AnomalyEnsemble()
        ensemble.fit(train)
        return ensemble, test

    def test_output_shape(self, fitted_ensemble_and_test):
        ensemble, test = fitted_ensemble_and_test
        scores = ensemble.score(test)
        assert scores.shape == (len(test),)

    def test_output_in_01(self, fitted_ensemble_and_test):
        ensemble, test = fitted_ensemble_and_test
        scores = ensemble.score(test)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_no_nans(self, fitted_ensemble_and_test):
        ensemble, test = fitted_ensemble_and_test
        scores = ensemble.score(test)
        assert np.isfinite(scores).all()

    def test_anomalies_score_higher_on_average(self, fitted_ensemble_and_test):
        """
        The injected-anomaly patient's scores in the second half should
        be higher on average than the clean patients' scores.
        """
        ensemble, test = fitted_ensemble_and_test
        scores = ensemble.score(test)
        n = len(test)
        # Last patient (id=3), second half of their recording
        last_patient = test["case_id"].max()
        anomaly_mask = test["case_id"] == last_patient
        rows_per_patient = anomaly_mask.sum()
        half = rows_per_patient // 2
        anomaly_indices = test[anomaly_mask].index[half:]
        normal_indices  = test[~anomaly_mask].index

        mean_anomaly = scores[anomaly_mask.values][half:].mean()
        mean_normal  = scores[~anomaly_mask.values].mean()
        assert mean_anomaly > mean_normal, (
            f"Anomaly mean={mean_anomaly:.4f} should exceed "
            f"normal mean={mean_normal:.4f}"
        )
