# 🏥 ICU Vital Signs Anomaly Detection

> Detect abnormal patterns in real-time vital sign monitoring data from surgical ICU patients.  
> Built for the **Vital Signs Anomaly Detection Sprint** competition using VitalDB data.

---

## 🧠 Problem Statement

Given time-series vital signs (HR, MBP, SpO2, Temp) from ICU patients, predict an `anomaly_score` between 0 and 1 for every timestamp. Higher scores = more abnormal physiological patterns.

This is a **fully unsupervised** problem — the training data contains no anomaly labels. The model must learn what "normal" looks like and flag deviations.

---

## 📁 Project Structure

```
icu-anomaly-detection/
│
├── data/                        # Place competition CSVs here (git-ignored)
│   ├── train_vitals.csv
│   ├── test_vitals.csv
│   └── README.md
│
├── src/                         # Core library
│   ├── config.py                # All hyperparameters and constants
│   ├── preprocessing.py         # Data cleaning and imputation
│   ├── features.py              # Feature engineering (80+ features)
│   └── models.py                # Anomaly detectors and ensemble
│
├── tests/                       # Unit tests (pytest)
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_models.py
│
├── outputs/                     # Generated files (git-ignored)
│   ├── models/                  # Saved model artifacts (.pkl)
│   └── submission.csv           # Competition submission
│
├── train.py                     # Entrypoint: fit models on training data
├── predict.py                   # Entrypoint: generate submission CSV
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

**1. Clone the repository**
```bash
git clone https://github.com/your-username/icu-anomaly-detection.git
cd icu-anomaly-detection
```

**2. Create a virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Place data files**
```
data/train_vitals.csv
data/test_vitals.csv
```

---

## 🚀 Usage

### Train
Fits the anomaly detection ensemble on training data and saves model artifacts:
```bash
python train.py
```
Optional arguments:
```bash
python train.py --train-path data/train_vitals.csv --model-dir outputs/models/
```

### Predict
Loads the saved model, scores the test set, and writes `outputs/submission.csv`:
```bash
python predict.py
```
Optional arguments:
```bash
python predict.py --test-path data/test_vitals.csv --output-path outputs/submission.csv
```

### Run Tests
```bash
pytest tests/ -v
```

---

## 🔬 Approach

### Data Cleaning
| Issue | Strategy | Clinical Rationale |
|---|---|---|
| Negative MBP | → NaN | Sensor artifact — physiologically impossible |
| HR > 300 bpm | → NaN | Signal noise above extreme physiological limit |
| Missing Temp (~52%) | LOCF → backfill → patient median | Most recent valid reading is best physiological estimate |
| Temp missingness flag | Binary column | Sensor dropout during procedures = clinically significant |

### Feature Engineering (80+ features)

| Group | Features | Why |
|---|---|---|
| **Clinical domain** | Shock Index (HR/MBP), hypoxia score, HR/MBP/Temp deviation | Validated clinical instability markers |
| **MEWS Rule Score** | Points-based (Modified Early Warning Score) | Hard floor: some readings are always anomalous |
| **Rolling z-scores** | Windows: 10s / 30s / 60s per vital | Temporal deviation from patient's own recent baseline |
| **Coefficient of variation** | CV = std/mean per window | Captures instability even when mean looks normal |
| **First derivative** | Rate of change per vital | Sudden spikes are anomalous |
| **Second derivative** | Acceleration per vital | A vital changing faster-and-faster is more dangerous than constant change |
| **Trend direction** | 10-sample rolling slope proxy | Sustained trends more alarming than momentary spikes |
| **Consecutive abnormal secs** | Duration out-of-range, per vital | 2-sec SpO2 dip = noise; 30-sec dip = emergency |
| **Patient baseline deviation** | vs. patient's own first 5% of readings | Each patient has their own physiological normal |
| **Inter-vital decoupling** | SpO2 ↔ HR correlation breakdown | Decoupling signals respiratory deterioration |
| **Concurrent deviation** | Count of vitals simultaneously > 2σ | Multi-vital anomalies are far more dangerous |

### Models

| Model | Weight | Rationale |
|---|---|---|
| **Isolation Forest** (global) | 40% | Best generalizer to unseen patients; primary detector |
| **Local Outlier Factor** | 20% | Density-based; catches anomalies in sparse regions of feature space |
| **Robust Mahalanobis** (MinCovDet) | 20% | Captures correlated multi-vital breakdowns that univariate models miss |
| **Clinical Rule Score** | 12% | Hard domain knowledge — unambiguous danger signals |
| **Rolling Extreme** | 8% | Composite z-score + acceleration + duration |

> **Per-patient Isolation Forest was removed** — it was trained and scored on the same patient's data (overfitting risk) and performs worse on the 75 unseen test patients.

### Ensemble & Post-processing
1. **Rank normalization** — converts each model's raw scores to uniform [0, 1] regardless of scale
2. **Weighted average** — configurable weights in `src/config.py`
3. **Sigmoid sharpening** — widens the gap between borderline and clear anomalies
4. **Causal temporal smoothing** — rolling max over 7 samples (~14 sec) per patient; a true clinical anomaly persists, so neighboring timestamps get elevated scores (improves AUC)

---

## 🧪 Testing

The test suite covers:

| File | Tests |
|---|---|
| `tests/test_preprocessing.py` | Cleaning (invalid → NaN), missingness flags, LOCF imputation, no-mutation contracts |
| `tests/test_features.py` | All feature groups present, no cross-patient leakage, consecutive anomaly detection |
| `tests/test_models.py` | Each model's fit/score interface, score range [0,1], no NaNs, anomalies score higher |

```bash
pytest tests/ -v --tb=short
```

---

## ⚙️ Configuration

All hyperparameters live in `src/config.py` — edit once, propagates everywhere:

```python
CONTAMINATION    = 0.05   # IF/LOF contamination rate (5% = conservative)
IF_N_ESTIMATORS  = 400    # Isolation Forest trees
ROLLING_WINDOWS  = [5, 15, 30]   # rolling feature windows (samples)
SMOOTHING_WINDOW = 7      # causal rolling-max window on final scores

ENSEMBLE_WEIGHTS = {
    "iso_global":      0.40,
    "lof":             0.20,
    "mahalanobis":     0.20,
    "clinical":        0.12,
    "rolling_extreme": 0.08,
}
```

---

## 📊 Submission Format

```
case_id,time_sec,anomaly_score
1,0,0.23
1,2,0.45
...
```
- `anomaly_score` in [0, 1]
- Every row in `test_vitals.csv` must have a score
- Validated automatically by `predict.py` before saving

---

## 🔄 Potential Improvements

- **Semi-supervised XGBoost** — use clinical rule scores as pseudo-labels on train, then train a supervised model
- **LSTM Autoencoder** — learn normal vital trajectories; high reconstruction error = anomaly
- **Bayesian changepoint detection** (BOCPD) — identify structural breaks in each patient's vital trajectory
- **Multiple imputation for Temp** — regress Temp from HR/MBP/SpO2 on available rows instead of LOCF

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| pandas | ≥ 2.0 | Data manipulation |
| numpy | ≥ 1.24 | Numerical computing |
| scikit-learn | ≥ 1.3 | Isolation Forest, LOF, MinCovDet, StandardScaler |
| scipy | ≥ 1.11 | Rank normalization, statistics |
| pytest | ≥ 7.4 | Unit testing |

---

## 📄 License

MIT License — see `LICENSE` for details.
