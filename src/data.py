"""Housing dataset loader (California Housing with synthetic fallback) & feature engineering."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

BASE_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

ENGINEERED_FEATURES = BASE_FEATURES + [
    "RoomsPerOccupant",
    "BedroomsRatio",
]


def load_housing_data(seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Load California Housing dataset, or generate a realistic synthetic fallback if offline."""
    try:
        bunch = fetch_california_housing(as_frame=True)
        df = bunch.frame.copy()
        return df, "sklearn_california_housing"
    except Exception:
        rng = np.random.default_rng(seed)
        n = 3000
        med_inc = np.clip(rng.lognormal(1.25, 0.42, size=n), 0.5, 15.0)
        house_age = rng.integers(1, 53, size=n).astype(float)
        ave_rooms = np.clip(rng.normal(5.4, 1.4, size=n), 1.5, 12.0)
        ave_bedrms = np.clip(ave_rooms * rng.uniform(0.16, 0.28, size=n), 0.5, 4.0)
        population = rng.integers(150, 4500, size=n).astype(float)
        ave_occup = np.clip(rng.normal(2.9, 0.8, size=n), 1.0, 8.0)
        latitude = rng.uniform(32.5, 41.9, size=n)
        longitude = rng.uniform(-124.3, -114.3, size=n)

        target = (
            0.42 * med_inc
            + 0.012 * house_age
            + 0.08 * ave_rooms
            - 0.14 * ave_occup
            - 0.18 * (latitude - 35.0)
            + rng.normal(0, 0.45, size=n)
        )
        target = np.clip(target, 0.4, 5.0)

        df = pd.DataFrame(
            {
                "MedInc": np.round(med_inc, 4),
                "HouseAge": house_age,
                "AveRooms": np.round(ave_rooms, 4),
                "AveBedrms": np.round(ave_bedrms, 4),
                "Population": population,
                "AveOccup": np.round(ave_occup, 4),
                "Latitude": np.round(latitude, 2),
                "Longitude": np.round(longitude, 2),
                "MedHouseVal": np.round(target, 4),
            }
        )
        return df, "synthetic_california_fallback"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-informed ratio features."""
    out = df.copy()
    out["RoomsPerOccupant"] = out["AveRooms"] / np.maximum(out["AveOccup"], 0.1)
    out["BedroomsRatio"] = out["AveBedrms"] / np.maximum(out["AveRooms"], 0.1)
    return out
