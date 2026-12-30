# House Price Estimator

A real estate median house value estimator on the **California Housing** dataset, comparing a **Ridge Regression** baseline against **HistGradientBoostingRegressor** with engineered ratio features and a FastAPI inference service.

## Problem

Linear models struggle to capture geographic and non-linear housing price interactions. Adding domain ratio features (`RoomsPerOccupant`, `BedroomsRatio`) and gradient boosting significantly improves prediction accuracy.

## Project Structure

```text
house-price-estimator/
├── src/
│   ├── __init__.py
│   ├── data.py        # California Housing loader (with offline synthetic fallback) & feature engineering
│   ├── train.py       # Ridge baseline vs HistGradientBoostingRegressor training
│   └── api.py         # FastAPI service (/health, /predict)
├── tests/
│   └── test_housing.py
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate:**
   ```bash
   python -m src.train
   ```

2. **Run tests:**
   ```bash
   python -m pytest -v
   ```

3. **Start FastAPI:**
   ```bash
   uvicorn src.api:app --reload
   ```

## Real Results

Evaluated on an 80/20 split of the **California Housing** dataset (`16,512` train / `4,128` test, target in `$100,000` units):

| Model | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: |
| Ridge Regression (Baseline) | 0.4862 | 0.6754 | 0.6519 |
| HistGradientBoostingRegressor | **0.3129** | **0.4698** | **0.8315** |

Tests: `3 passed in 7.88s` via `python -m pytest -v`.

## Limitations

- California Housing data reflects 1990 census block-group medians, not current market prices.
- Target values in the dataset are capped at `5.0` ($500,000), which clips high-end predictions.
