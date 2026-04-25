"""
preprocessing.py
----------------
Data cleaning and imputation for ICU vital signs data.

Functions
---------
clean_vitals(df)          — Remove physiologically impossible readings (sensor errors)
flag_missingness(df)      — Record which values were missing BEFORE imputation
impute_per_patient(df)    — LOCF → backfill → patient median → global median
preprocess(df)            — Full pipeline: clean → flag → impute
"""

import pandas as pd
import numpy as np

from src.config import VITALS, VALID_RANGES


def clean_vitals(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Set physiologically impossible readings to NaN so they are imputed
    rather than fed into feature engineering as corrupted values.

    Readings are considered invalid when they fall outside VALID_RANGES
    (e.g. negative MBP from sensor dropout, HR > 300 from signal noise).

    Parameters
    ----------
    df      : Raw DataFrame with vital sign columns.
    verbose : Print count of invalid readings per column.

    Returns
    -------
    Cleaned DataFrame (copy).
    """
    df = df.copy()
    df = df.sort_values(["case_id", "time_sec"]).reset_index(drop=True)

    for col, (lo, hi) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        invalid_mask = (df[col] < lo) | (df[col] > hi)
        if verbose and invalid_mask.sum() > 0:
            print(f"    {col}: {invalid_mask.sum():,} invalid readings → NaN")
        df.loc[invalid_mask, col] = np.nan

    return df


def flag_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary missingness-indicator columns BEFORE imputation.

    Clinical rationale: Temp sensor dropout correlates with procedural
    interventions (nurses disconnect sensors during surgery steps).
    The missingness pattern itself carries anomaly signal.

    Adds columns: temp_missing_flag (and others if needed in future).
    """
    df = df.copy()
    df["temp_missing_flag"] = df["Temp"].isna().astype(int)
    return df


def impute_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing vital signs using a cascading per-patient strategy:

    1. Forward-fill (LOCF)   — physiologically: the most recent valid
                               reading is the best estimate of current state.
    2. Backward-fill          — handles NaNs at the START of a recording
                               (no prior reading available).
    3. Patient median         — fills isolated long gaps using the patient's
                               own typical value (not population norm).
    4. Global median          — last resort for patients with > 95% missing.

    This hierarchy preserves individual patient physiology at each step.
    """
    df = df.copy()

    for col in VITALS:
        if col not in df.columns:
            continue
        # Step 1 & 2: LOCF then backfill within each patient
        df[col] = df.groupby("case_id")[col].transform(
            lambda x: x.ffill().bfill()
        )
        # Step 3: patient median for any remaining NaN
        patient_medians = df.groupby("case_id")[col].transform("median")
        # Step 4: global median as final fallback
        global_median = df[col].median()
        df[col] = df[col].fillna(patient_medians).fillna(global_median)

    return df


def preprocess(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. Sort by case_id, time_sec
    2. Clean invalid readings → NaN
    3. Flag Temp missingness (before imputation)
    4. Impute missing values

    Parameters
    ----------
    df      : Raw DataFrame loaded from CSV.
    verbose : Print cleaning statistics.

    Returns
    -------
    Preprocessed DataFrame ready for feature engineering.
    """
    if verbose:
        print("  Cleaning invalid readings...")
    df = clean_vitals(df, verbose=verbose)

    if verbose:
        print("  Flagging missingness indicators...")
    df = flag_missingness(df)

    if verbose:
        print("  Imputing missing values (LOCF → backfill → patient median → global median)...")
    df = impute_per_patient(df)

    remaining_nans = df[VITALS].isna().sum().sum()
    if verbose:
        print(f"  Imputation complete. Remaining NaNs: {remaining_nans}")

    return df
