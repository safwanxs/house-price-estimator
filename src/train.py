"""Train Ridge Regression baseline vs HistGradientBoostingRegressor."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ENGINEERED_FEATURES, add_engineered_features, load_housing_data


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(rmse, 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_and_evaluate(artifacts_dir: str | Path = "artifacts", seed: int = 42) -> dict:
    """Train Ridge baseline vs HistGradientBoostingRegressor and save best model."""
    df, source = load_housing_data(seed=seed)
    df = add_engineered_features(df)

    X = df[ENGINEERED_FEATURES]
    y = df["MedHouseVal"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=6, random_state=seed)

    ridge.fit(X_train, y_train)
    hgb.fit(X_train, y_train)

    ridge_pred = ridge.predict(X_test)
    hgb_pred = hgb.predict(X_test)

    ridge_m = _reg_metrics(y_test, ridge_pred)
    hgb_m = _reg_metrics(y_test, hgb_pred)

    best_name = "hist_gradient_boosting" if hgb_m["rmse"] <= ridge_m["rmse"] else "ridge"
    best_model = hgb if best_name == "hist_gradient_boosting" else ridge

    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out / "house_model.joblib")

    report = {
        "data_source": source,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "best_model": best_name,
        "models": {
            "ridge_baseline": ridge_m,
            "hist_gradient_boosting": hgb_m,
        },
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train House Price Estimator.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    args = parser.parse_args()
    print(json.dumps(train_and_evaluate(artifacts_dir=args.artifacts_dir), indent=2))


if __name__ == "__main__":
    main()
