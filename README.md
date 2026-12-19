# PureDrop Dairy: Milk Price Prediction

Machine learning project for PureDrop Dairy: forecasting milk selling prices
end to end (data, model, FastAPI deployment).

## Status
**Task 3 of 6:** time-series feature engineering. (Tasks 1-2 done)

| # | Task | Status |
|---|------|--------|
| 1 | Repo, data, initial notebook | Done |
| 2 | Baseline linear regression | Done |
| 3 | Time-series feature engineering | Done |
| 4 | Compare advanced regressors | Planned |
| 5 | FastAPI service + free deployment | Planned |
| 6 | Model card and hand-over | Planned |

## Project structure
```
pure-drop-milk-price/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── milk_prices.csv        # clean copy: columns date, price
├── scripts/
│   └── download_data.py       # fetches data and saves the CSV
└── notebooks/
    ├── 01_eda.ipynb           # summary stats + price-over-time plots
    ├── 02_baseline_model.ipynb  # baseline linear regression + evaluation
    └── 03_time_series_features.ipynb  # calendar, seasonality, lag, rolling features
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/01_eda.ipynb
```

## What the notebook shows
- Shape, column types and missing values
- Summary statistics (count, mean, std, min, quartiles, max, skewness) and date range
- Line chart of daily price over time, plus a monthly-average chart

## Baseline model results (Task 2)
Chronological 80/20 split (no shuffling), feature: days since start.

| Metric | Value |
|--------|-------|
| MAE | 0.0265 |
| RMSE | 0.0307 |
| R2 | -0.2796 |

The baseline beats a naive "predict the training mean" model on MAE (0.0265 vs
0.0527), but R2 is negative: a straight line cannot capture the yearly
seasonality in the data. Task 3 adds time-series features to fix this.

## Feature engineering results (Task 3)
Same linear regression, same chronological 80/20 split; only the features change.

| Feature set | MAE | RMSE | R2 |
|-------------|-----|------|----|
| Baseline (day_num) | 0.0267 | 0.0309 | -0.3161 |
| + Calendar | 0.0180 | 0.0214 | 0.3693 |
| + Seasonality (sin/cos) | 0.0081 | 0.0102 | 0.8570 |
| + Lags | 0.0081 | 0.0102 | 0.8568 |
| All features | 0.0082 | 0.0103 | 0.8541 |

Seasonality features gave almost all of the improvement. Lag and rolling
features did not help on this synthetic data (noise is independent day to
day); they should be re-tested on real data. Engineered data is saved to
`data/milk_features.csv` for Task 4.

## Data note (important)
The UCI "Milk Production" page linked in the brief is an HTML page, not a
downloadable CSV, and the well-known dataset of that name holds monthly milk
*production*, not price. So `scripts/download_data.py`:

1. tries to download the real data, and
2. if that fails, generates a **synthetic daily price series**
   (trend + yearly seasonality + noise, fixed seed) for 2022-01-01 to 2026-10-31.

**The data in `data/milk_prices.csv` is synthetic.** It is a stand-in so the
pipeline runs end to end, and can be replaced with PureDrop's real sales
history (same two columns: `date`, `price`) without changing the notebook.

## Author
Malik Abbas Ali. Ezitech internship, Task 1.
