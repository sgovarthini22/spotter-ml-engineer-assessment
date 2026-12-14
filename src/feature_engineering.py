
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate geographical distance in miles."""

    earth_radius = 3958.8

    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 2 * earth_radius * np.arcsin(
        np.sqrt(a.clip(0, 1))
    )


def engineer_features(df, negative_weight="missing"):

    df = df.copy()

    # Date features
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["day_of_year"] = df["date"].dt.day_of_year

    # Missing-value indicators
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["market_index_missing"] = (
        df["market_index"].isna().astype(int)
    )

    # Weight anomaly handling
    negative_mask = df["weight"] < 0

    df["negative_weight_flag"] = (
        negative_mask.fillna(False).astype(int)
    )

    if negative_weight == "absolute":
        df.loc[negative_mask, "weight"] = (
            df.loc[negative_mask, "weight"].abs()
        )

    elif negative_weight == "missing":
        df.loc[negative_mask, "weight"] = np.nan

    else:
        raise ValueError(
            "negative_weight must be 'absolute' or 'missing'"
        )

    # Route features
    df["route"] = (
        df["pickup"].astype(str)
        + "_to_"
        + df["delivery"].astype(str)
    )

    df["route_distance"] = haversine_distance(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"]
    )

    df["latitude_difference"] = (
        df["delivery_lat"] - df["pickup_lat"]
    )

    df["longitude_difference"] = (
        df["delivery_lon"] - df["pickup_lon"]
    )

    df["distance_ratio"] = (
        df["distance"] /
        df["route_distance"].replace(0, np.nan)
    )

    # Remove raw date and identifier from model features
    df = df.drop(
        columns=["date", "load_id"],
        errors="ignore"
    )

    return df


if __name__ == "__main__":

    train = pd.read_csv(DATA / "train-test.csv")
    validation = pd.read_csv(DATA / "validation.csv")

    train_features = engineer_features(
        train, negative_weight="missing"
    )

    validation_features = engineer_features(
        validation, negative_weight="missing"
    )

    print("\n========== FEATURE ENGINEERING ==========")

    print("Training shape:", train_features.shape)
    print("Validation shape:", validation_features.shape)

    print("\nGenerated columns:")
    print(train_features.columns.tolist())

    print("\nMissing values after processing:")
    print(train_features.isna().sum())

    print("\nCategorical columns:")
    print(
        train_features.select_dtypes(
            include=["object", "str", "category"]
        ).columns.tolist()
    )

    print("\nFEATURE ENGINEERING COMPLETED!")
