import fastf1
import pandas as pd
import os

fastf1.Cache.enable_cache("data/raw/cache")

# Ground effect era: 2022 regulations introduced, consistent through 2025.
# Collecting all four seasons gives ~4× more training data per circuit.
SEASONS = [2022, 2023, 2024, 2025]

# Max rounds per season — FastF1 will skip rounds that haven't happened yet
SEASON_ROUNDS = {
    2022: 22,
    2023: 22,
    2024: 24,
    2025: 24,  # will gracefully skip future rounds via try/except
}

COLUMNS = [
    "Season", "Round", "Circuit",
    "Driver", "Team",
    "LapNumber", "LapTime",
    "Stint", "Compound", "TyreLife", "FreshTyre",
    "AirTemp", "TrackTemp", "Rainfall",
    "PitOutTime", "PitInTime",
    "IsPersonalBest", "IsAccurate", "Deleted",
    "TrackStatus",
]


def get_race_laps(season, round_number):
    try:
        session = fastf1.get_session(season, round_number, "R")
        session.load(telemetry=False, weather=True, messages=False)
    except Exception as e:
        print(f"  Skipping {season} round {round_number}: {e}")
        return None

    laps = session.laps.copy()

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
    max_round = SEASON_ROUNDS[season]

    for round_number in range(1, max_round + 1):
        print(f"  {season} round {round_number}/{max_round}...")
        laps = get_race_laps(season, round_number)
        if laps is not None:
            all_laps.append(laps)

    if not all_laps:
        return None

    combined = pd.concat(all_laps, ignore_index=True)
    cols = [c for c in COLUMNS if c in combined.columns]
    return combined[cols]


if __name__ == "__main__":
    os.makedirs("data/raw/cache", exist_ok=True)

    all_seasons = []
    for season in SEASONS:
        season_path = f"data/raw/laps_{season}.csv"
        if os.path.exists(season_path):
            print(f"\n{season}: already collected, loading from {season_path}")
            df = pd.read_csv(season_path)
            all_seasons.append(df)
            continue

        print(f"\nCollecting {season} season...")
        df = collect_season(season)
        if df is not None:
            all_seasons.append(df)
            df.to_csv(season_path, index=False)
            print(f"  {len(df)} laps saved to {season_path}")

    combined = pd.concat(all_seasons, ignore_index=True)
    output_path = "data/raw/laps_2022_2025.csv"
    combined.to_csv(output_path, index=False)
    print(f"\nCombined: {len(combined)} laps saved to {output_path}")
    print(combined.groupby("Season")["Round"].nunique().rename("Rounds").to_string())
