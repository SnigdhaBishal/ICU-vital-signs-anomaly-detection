"""
features.py
-----------
Feature engineering for ICU vital signs anomaly detection.

All features are computed per-patient (grouped by case_id) to avoid
data leakage between patients and to capture each patient's own dynamics.

Feature Groups
--------------
A. Clinical domain features    — shock index, deviations, hypoxia score
B. MEWS-based rule score       — Modified Early Warning Score (hard thresholds)
C. Rolling time-series         — z-scores, std, coefficient of variation
D. Derivatives                 — first diff (speed), second diff (acceleration)
E. Trend direction             — rolling slope proxy over 10-sample window
F. Consecutive abnormal secs   — duration of sustained out-of-range readings
G. Patient baseline deviation  — deviation from patient's OWN early baseline
H. Inter-vital coupling        — SpO2/HR correlation breakdown (decoupling)
I. Composite interaction       — instability score, concurrent deviations
"""

import pandas as pd
import numpy as np

from src.config import (
    VITALS, NORMAL_RANGES, ROLLING_WINDOWS,
    TREND_WINDOW, BASELINE_PCT
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _consec_vec(x: pd.Series) -> pd.Series:
    """
    Fast vectorized consecutive-ones counter using cumsum-reset trick.
    O(n) — replaces a slow Python loop.

    For a binary series [0,0,1,1,1,0,1,1], returns [0,0,1,2,3,0,1,2].
    Multiplied by 2 (seconds per sample) to give duration in seconds.
    """
    arr = x.values.astype(int)
    b = arr != 0
    cumsum = b.cumsum()
    streak = cumsum - np.maximum.accumulate(cumsum * (~b))
    return pd.Series(streak * 2, index=x.index)   # ×2: each sample ≈ 2 sec


def _patient_baseline_dev(x: pd.Series) -> pd.Series:
    """
    Normalise each reading relative to the patient's own early-recording baseline.

    Uses the first BASELINE_PCT fraction of readings as the personal baseline.
    This is more meaningful than population norms because ICU patients have
    widely varying physiological setpoints (e.g. post-cardiac surgery HR of
    100 bpm is normal for THAT patient).

    Returns z-scores relative to the personal baseline mean/std.
    """
    n_baseline = max(1, int(len(x) * BASELINE_PCT))
    baseline_mean = x.iloc[:n_baseline].mean()
    baseline_std  = x.iloc[:n_baseline].std() + 1e-6
    return (x - baseline_mean) / baseline_std


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features from preprocessed vital signs data.

    Parameters
    ----------
    df : Preprocessed DataFrame (output of preprocessing.preprocess()).
         Must contain columns: case_id, time_sec, HR, MBP, SpO2, Temp,
         temp_missing_flag.

    Returns
    -------
    DataFrame with all original columns plus engineered features.
    Feature count: ~80 columns depending on window configuration.
    """
    df = df.copy()
    df = df.sort_values(["case_id", "time_sec"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # A. Clinical Domain Features
    # -----------------------------------------------------------------------

    # Shock Index: HR / MBP — values > 1.0 indicate haemodynamic instability.
    # A shock index above 1.2 is a validated clinical alarm threshold.
    df["shock_index"] = df["HR"] / df["MBP"].clip(lower=1)

    # Deviation from typical normal-range centres
    df["mbp_dev"]       = np.abs(df["MBP"]  - 75.0)   # centre of 50–120
    df["hr_dev"]        = np.abs(df["HR"]   - 75.0)   # centre of 40–150
    df["temp_dev"]      = np.abs(df["Temp"] - 37.0)   # normothermia
    df["hypoxia_score"] = (100 - df["SpO2"]).clip(lower=0)   # 0 when SpO2=100

    # -----------------------------------------------------------------------
    # B. MEWS-Based Clinical Rule Score
    # -----------------------------------------------------------------------
    # Each criterion adds points; total is a composite alarm severity score.
    # Adapted from Modified Early Warning Score used in ICU triage.

    df["clinical_score"] = 0.0

    # Heart Rate
    df.loc[df["HR"]  < 40,  "clinical_score"] += 3   # severe bradycardia
    df.loc[df["HR"]  > 130, "clinical_score"] += 2   # tachycardia
    df.loc[df["HR"]  > 150, "clinical_score"] += 3   # severe tachycardia (additive)

    # Mean Blood Pressure
    df.loc[df["MBP"] < 50,  "clinical_score"] += 3   # severe hypotension
    df.loc[df["MBP"] > 120, "clinical_score"] += 2   # hypertensive crisis

    # Oxygen Saturation
    df.loc[df["SpO2"] < 90, "clinical_score"] += 3   # severe hypoxia
    df.loc[df["SpO2"] < 94, "clinical_score"] += 1   # mild hypoxia (additive)

    # Temperature
    df.loc[df["Temp"] < 35, "clinical_score"] += 2   # hypothermia
    df.loc[df["Temp"] > 39, "clinical_score"] += 2   # fever

    # Haemodynamic instability composite
    df.loc[df["shock_index"] > 1.2, "clinical_score"] += 2

    # -----------------------------------------------------------------------
    # C. Rolling Time-Series Features (per patient, causal windows)
    # -----------------------------------------------------------------------
    # All rolling operations use groupby(case_id) so they never cross patient
    # boundaries — no data leakage between patients.

    for col in VITALS:
        grp = df.groupby("case_id")[col]

        for w in ROLLING_WINDOWS:
            roll_mean = grp.transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
            roll_std  = grp.transform(lambda x, w=w: x.rolling(w, min_periods=1).std().fillna(0))

            # Z-score vs local window: how many stds from recent self?
            df[f"{col}_zscore_{w}"] = (df[col] - roll_mean) / (roll_std + 1e-6)
            df[f"{col}_std_{w}"]    = roll_std

            # Coefficient of Variation: relative instability (std / mean)
            # A vital oscillating around its mean is unstable even if mean looks normal
            df[f"{col}_cv_{w}"] = roll_std / (roll_mean.abs() + 1e-6)

    # -----------------------------------------------------------------------
    # D. Derivatives — Speed and Acceleration
    # -----------------------------------------------------------------------

    for col in VITALS:
        # First derivative: rate of change (sudden spikes → high diff1)
        df[f"{col}_diff1"] = (
            df.groupby("case_id")[col]
              .transform(lambda x: x.diff().fillna(0))
        )
        df[f"{col}_diff1_abs"] = df[f"{col}_diff1"].abs()

        # Second derivative: acceleration (vital changing FASTER = more dangerous)
        df[f"{col}_diff2"] = (
            df.groupby("case_id")[col]
              .transform(lambda x: x.diff().diff().fillna(0))
        )
        df[f"{col}_diff2_abs"] = df[f"{col}_diff2"].abs()

    # -----------------------------------------------------------------------
    # E. Trend Direction
    # -----------------------------------------------------------------------
    # Sustained directional trends are clinically more alarming than
    # momentary spikes. We proxy the rolling slope as:
    #   trend = current_value - rolling_mean  (positive = trending up)
    # This avoids expensive polyfit while capturing the same direction signal.

    for col in VITALS:
        grp = df.groupby("case_id")[col]
        roll_mean = grp.transform(
            lambda x, w=TREND_WINDOW: x.rolling(w, min_periods=3).mean()
        )
        df[f"{col}_trend"] = (df[col] - roll_mean).fillna(0)

    # -----------------------------------------------------------------------
    # F. Consecutive Abnormal Seconds (Duration of Distress)
    # -----------------------------------------------------------------------
    # This is the single most clinically meaningful feature:
    # a 2-second SpO2 dip is a blip (sensor noise);
    # a 30-second SpO2 dip is a respiratory emergency.
    # Vectorized via cumsum-reset trick — O(n), not O(n²).

    for col, (lo, hi) in NORMAL_RANGES.items():
        flag_col = f"{col}_is_abnormal"
        df[flag_col] = ((df[col] < lo) | (df[col] > hi)).astype(int)
        df[f"{col}_consec_abnormal_secs"] = (
            df.groupby("case_id")[flag_col].transform(_consec_vec)
        )
        df.drop(columns=[flag_col], inplace=True)

    # -----------------------------------------------------------------------
    # G. Patient-Specific Baseline Deviation
    # -----------------------------------------------------------------------
    # Each ICU patient has their own physiological "normal".
    # Post-cardiac-surgery HR of 100 bpm ≠ stable patient HR of 100 bpm.
    # We use the patient's own first BASELINE_PCT readings as personal baseline.

    for col in VITALS:
        df[f"{col}_baseline_dev"] = (
            df.groupby("case_id")[col].transform(_patient_baseline_dev)
        )

    # -----------------------------------------------------------------------
    # H. Inter-Vital Coupling (SpO2 ↔ HR Decoupling)
    # -----------------------------------------------------------------------
    # In healthy patients, SpO2 and HR z-scores move in correlated ways.
    # During respiratory deterioration, SpO2 drops while HR rises —
    # the sign of their product flips from positive (coupled) to negative
    # (decoupled). Decoupling is a strong early-warning signal.

    df["spo2_hr_coupling"]  = (
        np.sign(df["SpO2_zscore_15"]) * np.sign(df["HR_zscore_15"])
    )
    df["vital_decoupling"]  = (df["spo2_hr_coupling"] < 0).astype(float)

    # -----------------------------------------------------------------------
    # I. Composite Interaction Features
    # -----------------------------------------------------------------------

    # Multivariate instability: sum of absolute z-scores across core vitals
    df["instability"] = (
        df["HR_zscore_15"].abs() +
        df["MBP_zscore_15"].abs() +
        df["SpO2_zscore_15"].abs()
    )

    # Concurrent deviation count: how many vitals are simultaneously > 2 std
    df["concurrent_dev"] = (
        (df["HR_zscore_5"].abs()   > 2).astype(int) +
        (df["MBP_zscore_5"].abs()  > 2).astype(int) +
        (df["SpO2_zscore_5"].abs() > 2).astype(int)
    )

    # Total acceleration magnitude across all vitals
    df["total_acceleration"] = (
        df["HR_diff2_abs"] + df["MBP_diff2_abs"] +
        df["SpO2_diff2_abs"] + df["Temp_diff2_abs"]
    )

    # Worst single vital: maximum consecutive-abnormal duration across all vitals
    consec_cols = [f"{c}_consec_abnormal_secs" for c in VITALS]
    df["max_consec_abnormal_secs"] = df[consec_cols].max(axis=1)

    # Rolling extremity composite (used as standalone model component)
    df["rolling_extreme"] = (
        df["HR_zscore_5"].abs()   +
        df["MBP_zscore_5"].abs()  +
        df["SpO2_zscore_5"].abs() +
        df["Temp_zscore_5"].abs() +
        df["total_acceleration"].clip(upper=10) +
        df["max_consec_abnormal_secs"].clip(upper=60)
    )

    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    """
    Return list of feature columns (everything except IDs and target).
    Call this AFTER engineer_features() to get the ML-ready feature list.
    """
    exclude = {"case_id", "time_sec", "is_anomaly"}
    return [c for c in df.columns if c not in exclude]
