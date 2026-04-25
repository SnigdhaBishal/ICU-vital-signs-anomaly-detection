"""
tests/test_features.py
-----------------------
Unit tests for feature engineering (src/features.py).
Run with: pytest tests/
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features import engineer_features, get_feature_cols, _consec_vec
from src.preprocessing import preprocess


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_clean_df(n_per_patient: int = 30, n_patients: int = 3) -> pd.DataFrame:
    """Generate a fully clean preprocessed DataFrame for feature tests."""
    np.random.seed(42)
    rows = []
    for pid in range(1, n_patients + 1):
        for t in range(n_per_patient):
            rows.append({
                "case_id":          pid,
                "time_sec":         t * 2,
                "HR":               75 + np.random.randn() * 3,
                "MBP":              80 + np.random.randn() * 5,
                "SpO2":             98 + np.random.randn() * 0.5,
                "Temp":             36.8 + np.random.randn() * 0.2,
                "temp_missing_flag": 0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# _consec_vec (internal helper)
# ---------------------------------------------------------------------------

class TestConsecVec:

    def test_basic_streak(self):
        x = pd.Series([0, 0, 1, 1, 1, 0, 1, 1])
        result = _consec_vec(x)
        # Streak counts (×2 for seconds): [0,0,2,4,6,0,2,4]
        expected = [0, 0, 2, 4, 6, 0, 2, 4]
        assert list(result) == expected

    def test_all_zeros(self):
        x = pd.Series([0, 0, 0, 0])
        result = _consec_vec(x)
        assert (result == 0).all()

    def test_all_ones(self):
        x = pd.Series([1, 1, 1, 1])
        result = _consec_vec(x)
        assert list(result) == [2, 4, 6, 8]

    def test_single_element_one(self):
        x = pd.Series([1])
        result = _consec_vec(x)
        assert result.iloc[0] == 2


# ---------------------------------------------------------------------------
# engineer_features
# ---------------------------------------------------------------------------

class TestEngineerFeatures:

    @pytest.fixture
    def feat_df(self):
        df = make_clean_df()
        return engineer_features(df)

    def test_output_has_more_columns_than_input(self, feat_df):
        assert feat_df.shape[1] > 10

    def test_shock_index_present(self, feat_df):
        assert "shock_index" in feat_df.columns

    def test_shock_index_positive(self, feat_df):
        assert (feat_df["shock_index"] >= 0).all()

    def test_clinical_score_non_negative(self, feat_df):
        assert (feat_df["clinical_score"] >= 0).all()

    def test_rolling_zscore_columns_exist(self, feat_df):
        for col in ["HR", "MBP", "SpO2", "Temp"]:
            for w in [5, 15, 30]:
                assert f"{col}_zscore_{w}" in feat_df.columns, \
                    f"Missing {col}_zscore_{w}"

    def test_diff1_columns_exist(self, feat_df):
        for col in ["HR", "MBP", "SpO2", "Temp"]:
            assert f"{col}_diff1" in feat_df.columns
            assert f"{col}_diff1_abs" in feat_df.columns

    def test_diff2_columns_exist(self, feat_df):
        for col in ["HR", "MBP", "SpO2", "Temp"]:
            assert f"{col}_diff2_abs" in feat_df.columns

    def test_consec_abnormal_secs_non_negative(self, feat_df):
        for col in ["HR", "MBP", "SpO2", "Temp"]:
            colname = f"{col}_consec_abnormal_secs"
            assert colname in feat_df.columns, f"Missing {colname}"
            assert (feat_df[colname] >= 0).all()

    def test_baseline_dev_columns_exist(self, feat_df):
        for col in ["HR", "MBP", "SpO2", "Temp"]:
            assert f"{col}_baseline_dev" in feat_df.columns

    def test_vital_decoupling_binary(self, feat_df):
        assert "vital_decoupling" in feat_df.columns
        unique_vals = set(feat_df["vital_decoupling"].unique())
        assert unique_vals.issubset({0.0, 1.0})

    def test_instability_non_negative(self, feat_df):
        assert (feat_df["instability"] >= 0).all()

    def test_concurrent_dev_range(self, feat_df):
        assert feat_df["concurrent_dev"].between(0, 4).all()

    def test_max_consec_abnormal_secs_present(self, feat_df):
        assert "max_consec_abnormal_secs" in feat_df.columns

    def test_no_nan_on_clean_input(self, feat_df):
        # Feature engineering should not introduce NaNs on clean input
        feature_cols = get_feature_cols(feat_df)
        nan_cols = [c for c in feature_cols if feat_df[c].isna().any()]
        assert len(nan_cols) == 0, f"NaN introduced in: {nan_cols}"

    def test_no_cross_patient_leakage(self, feat_df):
        """
        Rolling features must not bleed across patient boundaries.
        Check that the first sample of each patient's rolling features
        only reflects that patient's own data (diff1 should be 0 at start).
        """
        for pid in feat_df["case_id"].unique():
            first_row_mask = (feat_df["case_id"] == pid)
            first_idx = feat_df[first_row_mask].index[0]
            # diff1 at the very first timestep should be 0 (no previous reading)
            assert feat_df.loc[first_idx, "HR_diff1"] == 0.0, \
                f"Cross-patient leakage in HR_diff1 for patient {pid}"

    def test_row_count_preserved(self):
        df = make_clean_df()
        feat_df = engineer_features(df)
        assert len(feat_df) == len(df)

    def test_consec_abnormal_detects_sustained_anomaly(self):
        """
        Inject a sustained HR anomaly and verify consec_abnormal_secs increases.
        """
        df = make_clean_df(n_per_patient=20, n_patients=1)
        # Set HR readings 5–10 to be clearly below 40 bpm (abnormal)
        df.loc[5:10, "HR"] = 25.0
        feat_df = engineer_features(df)
        max_streak = feat_df["HR_consec_abnormal_secs"].max()
        # 6 consecutive abnormal samples × 2 sec each = at least 10 seconds
        assert max_streak >= 10, \
            f"Expected ≥10s consecutive abnormal, got {max_streak}"


# ---------------------------------------------------------------------------
# get_feature_cols
# ---------------------------------------------------------------------------

class TestGetFeatureCols:

    def test_excludes_id_cols(self):
        df = make_clean_df()
        feat_df = engineer_features(df)
        cols = get_feature_cols(feat_df)
        assert "case_id"  not in cols
        assert "time_sec" not in cols

    def test_excludes_target_if_present(self):
        df = make_clean_df()
        feat_df = engineer_features(df)
        feat_df["is_anomaly"] = 0   # simulate labeled train set
        cols = get_feature_cols(feat_df)
        assert "is_anomaly" not in cols

    def test_returns_list(self):
        df = make_clean_df()
        feat_df = engineer_features(df)
        cols = get_feature_cols(feat_df)
        assert isinstance(cols, list)
        assert len(cols) > 0
