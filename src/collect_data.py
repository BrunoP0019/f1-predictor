"""
collect_data.py

Pulls race weekend data (qualifying, race results, weather, pit stops) for a
range of F1 seasons using FastF1, and saves raw per-race data to data/raw/.

FastF1 caches every API response to disk, so re-running this script is cheap
after the first pass -- only new/changed sessions get re-downloaded.

Usage:
    python src/collect_data.py --start-year 2018 --end-year 2025
"""

import argparse
import os
import time

import fastf1
import pandas as pd

CACHE_DIR = "data/raw/fastf1_cache"
OUTPUT_DIR = "data/raw"


def setup_cache():
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)


def get_season_schedule(year: int) -> pd.DataFrame:
    """Return the race calendar for a season, excluding testing events."""
    schedule = fastf1.get_event_schedule(year)
    return schedule[schedule["EventFormat"] != "testing"]


def extract_race_weekend(year: int, round_number: int, event_name: str) -> dict | None:
    """
    Pull qualifying + race + weather + pit stop data for a single race weekend.
    Returns None if the session can't be loaded (e.g. cancelled race, no data yet).
    """
    try:
        quali = fastf1.get_session(year, round_number, "Q")
        quali.load(laps=False, telemetry=False, weather=False, messages=False)

        race = fastf1.get_session(year, round_number, "R")
        race.load(laps=True, telemetry=False, weather=True, messages=False)
    except Exception as e:
        print(f"  [skip] {year} R{round_number} {event_name}: {e}")
        return None

    # --- Qualifying results ---
    quali_results = quali.results[["DriverNumber", "Abbreviation", "TeamName", "Position", "Q1", "Q2", "Q3"]].copy()
    quali_results = quali_results.rename(columns={"Position": "QualiPosition"})

    # --- Race results ---
    race_results = race.results[
        ["DriverNumber", "Abbreviation", "TeamName", "Position", "GridPosition", "Status", "Points"]
    ].copy()
    race_results = race_results.rename(columns={"Position": "FinishPosition"})

    # --- Merge quali + race on driver ---
    merged = race_results.merge(
        quali_results[["DriverNumber", "QualiPosition", "Q1", "Q2", "Q3"]],
        on="DriverNumber",
        how="left",
    )
    merged["Year"] = year
    merged["Round"] = round_number
    merged["EventName"] = event_name

    # --- Weather summary (average across the race) ---
    if race.weather_data is not None and len(race.weather_data) > 0:
        w = race.weather_data
        merged["AirTemp"] = w["AirTemp"].mean()
        merged["TrackTemp"] = w["TrackTemp"].mean()
        merged["Humidity"] = w["Humidity"].mean()
        merged["Rainfall"] = w["Rainfall"].any()
    else:
        merged["AirTemp"] = None
        merged["TrackTemp"] = None
        merged["Humidity"] = None
        merged["Rainfall"] = None

    # --- Pit stop counts per driver ---
    try:
        laps = race.laps
        pit_counts = laps[laps["PitOutTime"].notna()].groupby("DriverNumber").size()
        merged["PitStopCount"] = merged["DriverNumber"].map(pit_counts).fillna(0).astype(int)
    except Exception:
        merged["PitStopCount"] = None

    return {"data": merged, "year": year, "round": round_number, "event": event_name}


def main(start_year: int, end_year: int, delay_seconds: float = 1.0):
    setup_cache()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_seasons = []

    for year in range(start_year, end_year + 1):
        print(f"\n=== Season {year} ===")
        schedule = get_season_schedule(year)

        season_rows = []
        for _, event in schedule.iterrows():
            round_number = event["RoundNumber"]
            event_name = event["EventName"]
            print(f"  Pulling {year} Round {round_number}: {event_name}...")

            result = extract_race_weekend(year, round_number, event_name)
            if result is not None:
                season_rows.append(result["data"])

            time.sleep(delay_seconds)  # be polite to the API, cache makes repeats free anyway

        if season_rows:
            season_df = pd.concat(season_rows, ignore_index=True)
            out_path = os.path.join(OUTPUT_DIR, f"races_{year}.csv")
            season_df.to_csv(out_path, index=False)
            print(f"  Saved {len(season_df)} driver-race rows to {out_path}")
            all_seasons.append(season_df)

    if all_seasons:
        full_df = pd.concat(all_seasons, ignore_index=True)
        full_path = os.path.join(OUTPUT_DIR, "races_all.csv")
        full_df.to_csv(full_path, index=False)
        print(f"\nDone. Combined dataset: {len(full_df)} rows saved to {full_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect F1 race weekend data via FastF1")
    parser.add_argument("--start-year", type=int, default=2018, help="First season to pull (inclusive)")
    parser.add_argument("--end-year", type=int, default=2025, help="Last season to pull (inclusive)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to sleep between race pulls")
    args = parser.parse_args()

    main(args.start_year, args.end_year, args.delay)
