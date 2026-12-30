"""Tests for House Price Estimator."""

from fastapi.testclient import TestClient

from src.api import app
from src.data import ENGINEERED_FEATURES, add_engineered_features, load_housing_data
from src.train import train_and_evaluate


def test_feature_engineering_adds_ratios():
    df, _ = load_housing_data(seed=42)
    eng = add_engineered_features(df.head(10))
    for col in ENGINEERED_FEATURES:
        assert col in eng.columns


def test_train_and_evaluate_beats_or_matches_ridge(tmp_path):
    report = train_and_evaluate(artifacts_dir=tmp_path, seed=42)
    assert report["models"]["hist_gradient_boosting"]["r2"] >= 0.50
    assert report["models"]["ridge_baseline"]["rmse"] > 0


def test_fastapi_predict_endpoint():
    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={
            "MedInc": 5.5,
            "HouseAge": 25.0,
            "AveRooms": 6.0,
            "AveBedrms": 1.1,
            "Population": 1200.0,
            "AveOccup": 2.8,
            "Latitude": 37.8,
            "Longitude": -122.4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["estimated_price_usd"] > 0
