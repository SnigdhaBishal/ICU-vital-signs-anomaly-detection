"""
config.py
---------
Central configuration for the ICU Vital Signs Anomaly Detection pipeline.
Edit values here — no need to touch any other file.
"""

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TRAIN_PATH  = "data/train_vitals.csv"
TEST_PATH   = "data/test_vitals.csv"
OUTPUT_DIR  = "outputs/"
SUBMISSION_FILENAME = "submission.csv"
MODEL_SAVE_PATH     = "outputs/models/"

# ---------------------------------------------------------------------------
# Vital sign column names
# ---------------------------------------------------------------------------
VITALS = ["HR", "MBP", "SpO2", "Temp"]
ID_COLS = ["case_id", "time_sec"]

# ---------------------------------------------------------------------------
# Data cleaning — sensor-error bounds
# Values outside these ranges are physiologically impossible → set to NaN
# ---------------------------------------------------------------------------
VALID_RANGES = {
    "HR":   (20,  300),   # bpm  — extreme safety bounds
    "MBP":  (10,  200),   # mmHg — negative values = sensor artifact
    "SpO2": (50,  100),   # %
    "Temp": (25,   45),   # °C
}

# ---------------------------------------------------------------------------
# Clinical normal ranges — used for consecutive-abnormal-seconds feature
# A sustained reading OUTSIDE these bounds is a true clinical alarm
# Source: standard ICU monitoring thresholds (Modified Early Warning Score)
# ---------------------------------------------------------------------------
NORMAL_RANGES = {
    "HR":   (40,  150),
    "MBP":  (50,  120),
    "SpO2": (90,  100),
    "Temp": (35.0, 39.5),
}

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_WINDOWS = [5, 15, 30]   # samples; each sample ≈ 2 sec → 10s / 30s / 60s
TREND_WINDOW    = 10             # samples for rolling trend (slope proxy)
BASELINE_PCT    = 0.05           # first 5% of each patient's recording = personal baseline
SMOOTHING_WINDOW = 7             # causal rolling-max window on final scores (~14 sec)

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
CONTAMINATION   = 0.05   # Isolation Forest + LOF contamination rate
                          # 5% = conservative; reduces false positives on unseen patients
IF_N_ESTIMATORS = 400    # Isolation Forest trees (more = more stable scores)
IF_MAX_SAMPLES  = 0.8    # fraction of train data per tree
LOF_N_NEIGHBORS = 20     # Local Outlier Factor neighbourhood size
MCD_SUPPORT     = 0.85   # MinCovDet support fraction (robust covariance)
LOF_MAX_TRAIN   = 30_000 # max rows to fit LOF on (O(n²) — subsampled for speed)
MCD_MAX_TRAIN   = 5_000  # max rows to fit MinCovDet on

RANDOM_STATE    = 42

# ---------------------------------------------------------------------------
# Ensemble weights  (must sum to 1.0)
# ---------------------------------------------------------------------------
ENSEMBLE_WEIGHTS = {
    "iso_global":      0.40,   # Isolation Forest — best generalizer to unseen patients
    "lof":             0.20,   # Local Outlier Factor — density-based
    "mahalanobis":     0.20,   # Robust Mahalanobis — catches correlated vital breakdowns
    "clinical":        0.12,   # Hard clinical rules — unambiguous danger signals
    "rolling_extreme": 0.08,   # Rolling z-score + acceleration + duration
}

assert abs(sum(ENSEMBLE_WEIGHTS.values()) - 1.0) < 1e-9, \
    "ENSEMBLE_WEIGHTS must sum to 1.0"

# ---------------------------------------------------------------------------
# LOF feature subset  (core clinical + new high-value features)
# ---------------------------------------------------------------------------
LOF_FEATURE_SUBSET = [
    "HR", "MBP", "SpO2", "Temp", "shock_index",
    "HR_zscore_5", "MBP_zscore_5", "SpO2_zscore_5",
    "instability", "concurrent_dev",
    "max_consec_abnormal_secs", "vital_decoupling",
    "HR_baseline_dev", "MBP_baseline_dev", "SpO2_baseline_dev",
]

# ---------------------------------------------------------------------------
# Mahalanobis feature subset
# ---------------------------------------------------------------------------
MAHA_FEATURE_SUBSET = [
    "HR", "MBP", "SpO2", "Temp", "shock_index",
    "hr_dev", "mbp_dev", "hypoxia_score", "temp_dev",
    "HR_baseline_dev", "MBP_baseline_dev", "SpO2_baseline_dev",
    "max_consec_abnormal_secs", "vital_decoupling",
]
