
import pandas as pd
import numpy as np

from pathlib import Path
from catboost import CatBoostRegressor

from feature_engineering import engineer_features


# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)


# Feature configuration
FEATURE_COLUMNS = [
    "pickup", "delivery",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight",
    "market_index", "quote_signal",
    "year", "month", "day",
    "day_of_week", "is_weekend",
    "day_of_year",
    "weight_missing", "market_index_missing",
    "negative_weight_flag",
    "route", "route_distance",
    "latitude_difference",
    "longitude_difference",
    "distance_ratio"
]

CATEGORICAL_FEATURES = [
    "pickup", "delivery", "equipment", "route"
]


def prepare_features(df):
    """Add missing optional columns required by feature engineering."""

    df = df.copy()

    optional_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal"
    ]

    for column in optional_columns:
        if column not in df.columns:
            df[column] = np.nan

    return engineer_features(
        df,
        negative_weight="absolute"
    )


def main():

    print("\n========== PHASE 4: FINAL MODEL ==========")

    # 1. Load complete training data
    train_df = pd.read_csv(DATA / "train-test.csv")

    print("Training dataset:", train_df.shape)

    # 2. Engineer features
    train_features = prepare_features(train_df)

    X_train = train_features[FEATURE_COLUMNS]
    y_train = train_df["posted_rate"]

    # 3. Train selected model on all training rows
    print("\nTraining final CatBoost model...")

    model = CatBoostRegressor(
        iterations=168,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=42,
        verbose=50,
        allow_writing_files=False,
        thread_count=-1
    )

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_FEATURES
    )

    model.save_model(MODELS / "catboost_final.cbm")

    print("Final model saved successfully.")

    # 4. Predict assessment validation data
    validation_df = pd.read_csv(DATA / "validation.csv")
    template_df = pd.read_csv(
        DATA / "validation-predictions-template.csv"
    )

    validation_features = prepare_features(validation_df)
    X_validation = validation_features[FEATURE_COLUMNS]

    validation_predictions = model.predict(X_validation)

    prediction_df = pd.DataFrame({
        "load_id": validation_df["load_id"],
        "predicted_rate": validation_predictions
    })

    # Match the exact template order
    final_validation = template_df[["load_id"]].merge(
        prediction_df,
        on="load_id",
        how="left",
        validate="one_to_one"
    )

    if final_validation["predicted_rate"].isna().any():
        raise ValueError("Missing validation predictions detected.")

    final_validation.to_csv(
        ROOT / "validation_predictions.csv",
        index=False
    )

    print("\nValidation predictions saved.")
    print("Rows:", len(final_validation))

    # 5. Predict December chart inputs
    december_df = pd.read_csv(
        DATA / "december-chart-inputs.csv"
    )

    december_features = prepare_features(december_df)
    X_december = december_features[FEATURE_COLUMNS]

    december_predictions = model.predict(X_december)

    december_output = december_df.copy()
    december_output["predicted_rate"] = december_predictions

    december_output.to_csv(
        OUTPUTS / "december_predictions.csv",
        index=False
    )

    print("\nDecember predictions saved.")
    print("Rows:", len(december_output))

    # 6. Final checks
    for filename, df in [
        ("Validation", final_validation),
        ("December", december_output)
    ]:
        values = df["predicted_rate"]

        if not np.isfinite(values).all():
            raise ValueError(f"{filename}: Non-finite predictions found.")

        if (values <= 0).any():
            raise ValueError(f"{filename}: Non-positive predictions found.")

        print(
            f"{filename} prediction range:",
            round(values.min(), 2),
            "to",
            round(values.max(), 2)
        )

    print("\n========== PHASE 4 COMPLETED ==========")


if __name__ == "__main__":
    main()
