"""
train_model.py

Trains two models on the engineered feature set:
  1. A regressor predicting finishing position (lower = better)
  2. A classifier predicting podium finish (top 3)

Includes a deliberately simple baseline (qualifying position only) so you
can see -- and report -- how much each added feature actually helps.

Usage:
    python src/train_model.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, precision_score, recall_score

DATA_PATH = "data/processed/race_features.csv"
MODELS_DIR = "models"

FEATURE_COLS = [
    "QualiPosition",
    "GridPosition",
    "DriverRollingForm",
    "TeamRollingForm",
    "DriverDNFRate",
    "DriverAvgRaceDayGain",
    "DriverTrackAvgFinish",
    "AirTemp",
    "TrackTemp",
    "Rainfall",
    "PitStopCount",
]


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["FinishPosition"])  # can't train on rows with no outcome
    return df


def time_based_split(df: pd.DataFrame, test_fraction: float = 0.2):
    """
    Splits chronologically rather than randomly. This matters a lot here --
    a random split would let the model 'see' a driver's 2024 form while
    predicting their 2022 results, which wildly overstates real performance.
    """
    df = df.sort_values(["Year", "Round"]).reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def prepare_X_y(df: pd.DataFrame, target: str):
    X = df[FEATURE_COLS].copy()
    X["Rainfall"] = X["Rainfall"].astype(float)
    X = X.fillna(X.median(numeric_only=True))
    y = df[target]
    return X, y


def train_position_models(train_df, test_df):
    X_train, y_train = prepare_X_y(train_df, "FinishPosition")
    X_test, y_test = prepare_X_y(test_df, "FinishPosition")

    # --- Baseline: qualifying position only ---
    baseline = LinearRegression()
    baseline.fit(X_train[["QualiPosition"]], y_train)
    baseline_pred = baseline.predict(X_test[["QualiPosition"]])
    baseline_mae = mean_absolute_error(y_test, baseline_pred)

    # --- Full model: gradient boosting on all engineered features ---
    gbr = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    gbr.fit(X_train, y_train)
    gbr_pred = gbr.predict(X_test)
    gbr_mae = mean_absolute_error(y_test, gbr_pred)

    print("\n--- Finishing Position Prediction ---")
    print(f"Baseline (quali position only)  MAE: {baseline_mae:.2f} positions")
    print(f"Full model (all features)       MAE: {gbr_mae:.2f} positions")
    print(f"Improvement: {baseline_mae - gbr_mae:.2f} positions "
          f"({100 * (baseline_mae - gbr_mae) / baseline_mae:.1f}% better)")

    importances = pd.Series(gbr.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances)

    return gbr, baseline


def train_podium_models(train_df, test_df):
    X_train, y_train = prepare_X_y(train_df, "Podium")
    X_test, y_test = prepare_X_y(test_df, "Podium")

    baseline = LogisticRegression(max_iter=1000)
    baseline.fit(X_train[["QualiPosition"]], y_train)
    baseline_pred = baseline.predict(X_test[["QualiPosition"]])

    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    clf.fit(X_train, y_train)
    clf_pred = clf.predict(X_test)

    print("\n--- Podium (Top 3) Prediction ---")
    print(f"Baseline accuracy:  {accuracy_score(y_test, baseline_pred):.3f}")
    print(f"Full model accuracy: {accuracy_score(y_test, clf_pred):.3f}")
    print(f"Full model precision: {precision_score(y_test, clf_pred):.3f}")
    print(f"Full model recall:    {recall_score(y_test, clf_pred):.3f}")

    return clf, baseline


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_data()
    train_df, test_df = time_based_split(df)

    print(f"Train set: {len(train_df)} rows ({train_df['Year'].min()}-{train_df['Year'].max()})")
    print(f"Test set:  {len(test_df)} rows ({test_df['Year'].min()}-{test_df['Year'].max()})")

    position_model, position_baseline = train_position_models(train_df, test_df)
    podium_model, podium_baseline = train_podium_models(train_df, test_df)

    with open(os.path.join(MODELS_DIR, "position_model.pkl"), "wb") as f:
        pickle.dump(position_model, f)
    with open(os.path.join(MODELS_DIR, "podium_model.pkl"), "wb") as f:
        pickle.dump(podium_model, f)

    print(f"\nModels saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
