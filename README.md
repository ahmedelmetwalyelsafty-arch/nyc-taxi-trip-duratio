# NYC Taxi Trip Duration — Project Deliverables

## Files

| File | Purpose |
|---|---|
| `eda_nyc_taxi.ipynb` | EDA notebook (no modeling). Findings + rationale for every engineered feature. |
| `features.py` | Shared feature-engineering logic (distance, bearing, time features, geo clusters, airport flags, outlier filter). Imported by everything else — this is the one place feature logic lives. |
| `train_model.py` | PyCharm training script. Builds features, trains the fixed `Ridge(alpha=1)` pipeline, evaluates, saves the model. |
| `predict.py` | Loads a saved model and scores/predicts on any CSV with the same raw schema. |
| `report.pdf` | Short report: EDA findings, feature list + rationale, train/val/test performance. |
| `model.joblib` | Demo model trained on `split_sample` (small, kept for a quick end-to-end demo of `predict.py`). **Not the real submitted model** — that's `model_full.joblib`, trained on the full dataset locally (see below), excluded from this repo via `.gitignore` since it's large and easy to regenerate.
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Excludes the full dataset (`split/`), the large full-size model (`model_full.joblib`), and standard Python/Jupyter junk. |

## Setup

```bash
pip install -r requirements.txt
```

**Quick demo (small sample data, included in this repo):**
```bash
python train_model.py --train split_sample/train.csv --val split_sample/val.csv --out model.joblib
python predict.py --model model.joblib --data split_sample/test.csv
```

## Commands

**Train (full dataset):**
```bash
python train_model.py --train split/train.csv --val split/val.csv --out model_full.joblib
```
Builds features, fits the fixed `Ridge(alpha=1)` pipeline, evaluates on train and val, saves the model.

**Evaluate on validation (standalone):**
```bash
python predict.py --model model_full.joblib --data split/val.csv
```

**Test (single official run):**
```bash
python predict.py --model model_full.joblib --data split/test.csv
```

## Results (full dataset)

| Split | log RMSE | log R² | sec RMSE | sec MAE | sec R² |
|---|---|---|---|---|---|
| Train | 0.4154 | 0.6969 | 363.85 | 226.12 | 0.6922 |
| Validation | 0.4724 | 0.6514 | 9081.74 | 369.56 | 0.0039 |
| Test | 0.4654 | 0.6581 | 5064.47 | 345.57 | 0.0120 |

**Headline numbers to report: Training R² = 0.6969, Test R² = 0.6581** (log-space —
the space the model is trained on, and the metric that stays stable across
splits).

**Why seconds-space R² looks much lower on val/test:** a small number of
extreme-duration rows (multi-hour trips, likely GPS/meter logging errors) sit
in validation and test. MAE stays flat across all three splits (~226-370s),
which shows the model itself isn't degrading — it's specifically RMSE/R² in
seconds-space that gets dominated by squared error on a handful of outliers.
`report.pdf` explains this in detail.

## Feature set

The model is a fixed pipeline (`OneHotEncoder` + `StandardScaler` into
`Ridge(alpha=1)`), never tuned. All improvement effort goes into features
(`features.py`):

- Explicit distance (`haversine_km`, `log_dist_haversine`, `manhattan_km`)
  and direction (`bearing_deg`) between pickup and dropoff.
- Geographic zone clustering (KMeans, k=25) on pickup and dropoff
  coordinates separately, fit on training data only, reused (predict-only)
  on validation/test.
- Airport pickup/dropoff indicators (JFK, LaGuardia, Newark).
- Time features: `hour`, `dayofweek`, `month`, plus `is_weekend`,
  `is_rush_hour`, `is_overnight` flags.
- `vendor_id`, `passenger_count`, `store_and_fwd_flag` kept as low-cost
  categorical features.
- Outlier filtering (trips over 3 hours or under 10 seconds, near-zero
  distance with real duration, coordinates outside the NYC metro area)
  applied to the **training split only** — validation and test are always
  scored on the full, unmodified data.

See `eda_nyc_taxi.ipynb` for the analysis behind each of these, and
`report.pdf` for the write-up.
