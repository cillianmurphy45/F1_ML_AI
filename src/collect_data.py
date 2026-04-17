import fastf1
import pandas as pd
import os

fastf1.Cache.enable_cache("data/raw/cache")

SEASON = 2024

# 2024 had 24 rounds
ROUNDS = range(1, 25)

def get_race_laps(season, round_number):
    try:
        session = fastf1.get_session(season, round_number, "R")
        session.load(telemetry=False, weather=True, messages=False)
    except Exception as e:
        print(f"  Skipping round {round_number}: {e}")
        return None

    laps = session.laps.copy()

    # Attach weather (track/air temp) — averaged across the session
    if session.weather_data is not None and not session.weather_data.empty:
        weather = session.weather_data
        laps["AirTemp"] = weather["AirTemp"].mean()
        laps["TrackTemp"] = weather["TrackTemp"].mean()
        laps["Rainfall"] = weather["Rainfall"].any().astype(int)
    else:
        laps["AirTemp"] = None
        laps["TrackTemp"] = None
        laps["Rainfall"] = 0

    laps["Circuit"] = session.event["EventName"]
    laps["Season"] = season
    laps["Round"] = round_number

    return laps


def collect_season(season):
    all_laps = []

    for round_number in ROUNDS:
        print(f"Fetching round {round_number} / {max(ROUNDS)}...")
        laps = get_race_laps(season, round_number)
        if laps is not None:
            all_laps.append(laps)

    combined = pd.concat(all_laps, ignore_index=True)

    # Keep only the columns we need for modelling
    columns = [
        "Season", "Round", "Circuit",
        "Driver", "Team",
        "LapNumber", "LapTime",
        "Stint", "Compound", "TyreLife", "FreshTyre",
        "AirTemp", "TrackTemp", "Rainfall",
        "PitOutTime", "PitInTime",
        "IsPersonalBest", "IsAccurate", "Deleted",
        "TrackStatus",
    ]

    # Only keep columns that actually exist (FastF1 versions vary slightly)
    columns = [c for c in columns if c in combined.columns]
    combined = combined[columns]

    return combined


if __name__ == "__main__":
    os.makedirs("data/raw/cache", exist_ok=True)

    print(f"Collecting {SEASON} season data...")
    df = collect_season(SEASON)

    output_path = f"data/raw/laps_{SEASON}.csv"
    df.to_csv(output_path, index=False)
    print(f"\nDone. {len(df)} laps saved to {output_path}")
    print(df.head())
