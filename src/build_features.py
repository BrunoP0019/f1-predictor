"""
build_features.py

Takes the raw per-race dataset (data/raw/races_all.csv) and engineers the
features that actually make this an interesting ML problem: rolling driver
form, rolling team form, qualifying-to-race deltas, track-specific history,
and reliability rate.

Usage:
    python src/build_features.py
"""

import os

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/races_all.csv"
OUTPUT_PATH = "data/processed/race_features.csv"

ROLLING_WINDOW = 5  # number of past races to average over for "recent form"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    # Sort chronologically -- critical, since every rolling feature below
    # depends on not leaking future races into "recent form"
    df = df.sort_values(["Year", "Round"]).reset_index(drop=True)
    return df


def add_dnf_flag(df: pd.DataFrame) -> pd.DataFrame:
    finished_statuses = {"Finished"}
    # FastF1 status strings include things like "+1 Lap" for lapped-but-classified
    df["DidNotFinish"] = ~(
        df["Status"].isin(finished_statuses) | df["Status"].str.contains(r"\+\d+ Lap", na=False)
    )
    return df


def add_rolling_driver_form(df: pd.DataFrame) -> pd.DataFrame:
    """Average finishing position over the driver's last N races, computed
    using only races strictly before the current one (no leakage)."""
    df["DriverRollingForm"] = (
        df.groupby("Abbreviation")["FinishPosition"]
        .transform(lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
    )
    return df


def add_rolling_team_form(df: pd.DataFrame) -> pd.DataFrame:
    df["TeamRollingForm"] = (
        df.groupby("TeamName")["FinishPosition"]
        .transform(lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
    )
    return df


def add_driver_dnf_rate(df: pd.DataFrame) -> pd.DataFrame:
    df["DriverDNFRate"] = (
        df.groupby("Abbreviation")["DidNotFinish"]
        .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    )
    return df


def add_quali_to_race_delta_history(df: pd.DataFrame) -> pd.DataFrame:
    """Historically, how many positions does this driver gain/lose between
    qualifying and the finish? Positive = gains positions on race day."""
    df["QualiRaceDelta"] = df["QualiPosition"] - df["FinishPosition"]
    df["DriverAvgRaceDayGain"] = (
        df.groupby("Abbreviation")["QualiRaceDelta"]
        .transform(lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean())
    )
    return df


def add_track_history(df: pd.DataFrame) -> pd.DataFrame:
    """Driver's average finishing position at this specific track historically."""
    df["DriverTrackAvgFinish"] = (
        df.groupby(["Abbreviation", "EventName"])["FinishPosition"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    return df


def add_podium_target(df: pd.DataFrame) -> pd.DataFrame:
    df["Podium"] = (df["FinishPosition"] <= 3).astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_dnf_flag(df)
    df = add_rolling_driver_form(df)
    df = add_rolling_team_form(df)
    df = add_driver_dnf_rate(df)
    df = add_quali_to_race_delta_history(df)
    df = add_track_history(df)
    df = add_podium_target(df)

    # Early-season rows won't have rolling history yet -- fill with a
    # reasonable neutral value (mid-grid) rather than dropping them
    fill_cols = [
        "DriverRollingForm", "TeamRollingForm", "DriverDNFRate",
        "DriverAvgRaceDayGain", "DriverTrackAvgFinish",
    ]
    for col in fill_cols:
        df[col] = df[col].fillna(df[col].median())

    return df


def main():
    os.makedirs("data/processed", exist_ok=True)
    df = load_raw()
    df = build_features(df)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows with engineered features to {OUTPUT_PATH}")
    print(f"\nFeature columns added:")
    new_cols = [
        "DidNotFinish", "DriverRollingForm", "TeamRollingForm", "DriverDNFRate",
        "QualiRaceDelta", "DriverAvgRaceDayGain", "DriverTrackAvgFinish", "Podium",
    ]
    print(df[new_cols].describe())


if __name__ == "__main__":
    main()
