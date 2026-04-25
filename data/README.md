# Data Directory

Place the competition data files here before running the pipeline:

```
data/
├── train_vitals.csv   ← labeled training data (download from competition)
└── test_vitals.csv    ← unlabeled test data   (download from competition)
```

These files are excluded from Git via `.gitignore` (too large, competition rules).

## Column Reference

| Column     | Description                        | Normal Range    |
|------------|------------------------------------|-----------------|
| case_id    | Unique patient identifier          | —               |
| time_sec   | Timestamp in seconds               | —               |
| HR         | Heart Rate (bpm)                   | 40 – 150        |
| MBP        | Mean Blood Pressure (mmHg)         | 50 – 120        |
| SpO2       | Oxygen Saturation (%)              | 90 – 100        |
| Temp       | Body Temperature (°C)              | 35.0 – 39.5     |
| is_anomaly | Ground truth label (train only)    | 0 = normal, 1 = anomaly |
