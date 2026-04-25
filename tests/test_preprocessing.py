"""
tests/test_preprocessing.py
----------------------------
Unit tests for data cleaning and imputation (src/preprocessing.py).
Run with: pytest tests/
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import clean_vitals, flag_missingness, impute_per_patient, preprocess
from src.config import VITALS, VALID_RANGES, NORMAL_RANGES


# ---------------------------------------------------------------------------
# Fixtures — minimal synthetic DataFrames
# ---------------------------------------------------------------------------

def make_df(**overrides):
    """
    Create a tiny 3-patient DataFrame with clean vitals by default.
    Pass column=value to override specific cells.
    """
    data = {
        "case_id":  [1, 1, 1, 2, 2, 2, 3, 3, 3],
        "time_sec": [0, 2, 4, 0, 2, 4, 0, 2, 4],
        "HR":       [75, 76, 74, 80, 81, 79, 70, 71, 69],
        "MBP":      [80, 82, 79, 75, 76, 74, 85, 86, 84],
        "SpO2":     [98, 99, 97, 96, 97, 95, 99, 98, 97],
        "Temp":     [36.5, 36.6, 36.4, 37.0, 37.1, 36.9, 36.8, 36.9, 36.7],
    }
    df = pd.DataFrame(data)
    for col, val in overrides.items():
        df[col] = val
    return df


# ---------------------------------------------------------------------------
# clean_vitals
# ---------------------------------------------------------------------------

class TestCleanVitals:

    def test_negative_mbp_becomes_nan(self):
        df = make_df()
        df.loc[0, "MBP"] = -5   # sensor artifact
        cleaned = clean_vitals(df, verbose=False)
        assert pd.isna(cleaned.loc[0, "MBP"]), "Negative MBP should become NaN"

    def test_valid_values_unchanged(self):
        df = make_df()
        cleaned = clean_vitals(df, verbose=False)
        assert cleaned["HR"].isna().sum() == 0
        assert cleaned["MBP"].isna().sum() == 0
        assert cleaned["SpO2"].isna().sum() == 0
        assert cleaned["Temp"].isna().sum() == 0

    def test_hr_above_max_becomes_nan(self):
        df = make_df()
        df.loc[2, "HR"] = 350   # above VALID_RANGES upper bound of 300
        cleaned = clean_vitals(df, verbose=False)
        assert pd.isna(cleaned.loc[2, "HR"])

    def test_spo2_below_min_becomes_nan(self):
        df = make_df()
        df.loc[1, "SpO2"] = 30   # below VALID_RANGES lower bound of 50
        cleaned = clean_vitals(df, verbose=False)
        assert pd.isna(cleaned.loc[1, "SpO2"])

    def test_exactly_at_boundary_is_valid(self):
        df = make_df()
        df.loc[0, "HR"] = VALID_RANGES["HR"][0]   # exactly at lower bound
        cleaned = clean_vitals(df, verbose=False)
        assert not pd.isna(cleaned.loc[0, "HR"]), "Boundary value should remain valid"

    def test_output_sorted_by_case_time(self):
        df = make_df()
        df = df.sample(frac=1, random_state=42)   # shuffle
        cleaned = clean_vitals(df, verbose=False)
        assert list(cleaned["case_id"]) == sorted(cleaned["case_id"].tolist())

    def test_returns_copy(self):
        df = make_df()
        df.loc[0, "MBP"] = -1
        cleaned = clean_vitals(df, verbose=False)
        assert not pd.isna(df.loc[0, "MBP"]), "Original DataFrame must not be mutated"


# ---------------------------------------------------------------------------
# flag_missingness
# ---------------------------------------------------------------------------

class TestFlagMissingness:

    def test_temp_missing_flag_set_when_nan(self):
        df = make_df()
        df.loc[3, "Temp"] = np.nan
        flagged = flag_missingness(df)
        assert flagged.loc[3, "temp_missing_flag"] == 1

    def test_temp_missing_flag_zero_when_present(self):
        df = make_df()
        flagged = flag_missingness(df)
        assert (flagged["temp_missing_flag"] == 0).all()

    def test_flag_column_added(self):
        df = make_df()
        flagged = flag_missingness(df)
        assert "temp_missing_flag" in flagged.columns

    def test_original_not_mutated(self):
        df = make_df()
        _ = flag_missingness(df)
        assert "temp_missing_flag" not in df.columns


# ---------------------------------------------------------------------------
# impute_per_patient
# ---------------------------------------------------------------------------

class TestImputePerPatient:

    def test_no_nans_after_imputation(self):
        df = make_df()
        df.loc[0, "HR"]   = np.nan
        df.loc[4, "MBP"]  = np.nan
        df.loc[8, "Temp"] = np.nan
        imputed = impute_per_patient(df)
        assert imputed[VITALS].isna().sum().sum() == 0

    def test_locf_fills_forward(self):
        df = make_df()
        df.loc[1, "HR"] = np.nan   # patient 1, second reading
        imputed = impute_per_patient(df)
        # Should be filled with the previous reading (row 0)
        assert imputed.loc[1, "HR"] == df.loc[0, "HR"]

    def test_backfill_fills_leading_nan(self):
        df = make_df()
        df.loc[0, "SpO2"] = np.nan   # patient 1, FIRST reading — no prior value
        imputed = impute_per_patient(df)
        # Should backfill from row 1
        assert imputed.loc[0, "SpO2"] == df.loc[1, "SpO2"]

    def test_patient_median_used_when_all_invalid(self):
        """All readings for one vital in one patient are NaN → patient median."""
        df = make_df()
        df.loc[df["case_id"] == 1, "Temp"] = np.nan
        imputed = impute_per_patient(df)
        # Temp for case 1 should be filled (not NaN)
        assert imputed.loc[imputed["case_id"] == 1, "Temp"].isna().sum() == 0

    def test_returns_copy(self):
        df = make_df()
        df.loc[0, "HR"] = np.nan
        imputed = impute_per_patient(df)
        assert pd.isna(df.loc[0, "HR"]), "Original DataFrame must not be mutated"


# ---------------------------------------------------------------------------
# preprocess (integration)
# ---------------------------------------------------------------------------

class TestPreprocess:

    def test_no_nans_in_vitals_after_full_pipeline(self):
        df = make_df()
        df.loc[0, "MBP"]  = -5       # invalid → NaN → imputed
        df.loc[3, "Temp"] = np.nan   # already NaN → imputed
        processed = preprocess(df, verbose=False)
        assert processed[VITALS].isna().sum().sum() == 0

    def test_temp_missing_flag_present(self):
        df = make_df()
        df.loc[2, "Temp"] = np.nan
        processed = preprocess(df, verbose=False)
        assert "temp_missing_flag" in processed.columns
        assert processed.loc[2, "temp_missing_flag"] == 1

    def test_row_count_preserved(self):
        df = make_df()
        processed = preprocess(df, verbose=False)
        assert len(processed) == len(df)

    def test_columns_superset_of_input(self):
        df = make_df()
        processed = preprocess(df, verbose=False)
        for col in df.columns:
            assert col in processed.columns
