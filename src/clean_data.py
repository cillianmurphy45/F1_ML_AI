import pandas as pd
import numpy as np
import os

# Use multi-season data if available, fall back to 2024-only
MULTI_SEASON_PATH = "data/raw/laps_2022_2025.csv"
SINGLE_SEASON_PATH = "data/raw/laps_2024.csv"

if os.path.exists(MULTI_SEASON_PATH):
    df = pd.read_csv(MULTI_SEASON_PATH)
    output_suffix = "2022_2025"
    print(f"Using multi-season data: {len(df)} laps from {MULTI_SEASON_PATH}")
else:
    df = pd.read_csv(SINGLE_SEASON_PATH)
    output_suffix = "2024"
    print(f"Multi-season file not found, falling back to {SINGLE_SEASON_PATH}")

# Convert LapTime from timedelta string to seconds
df["LapTime"] = pd.to_timedelta(df["LapTime"]).dt.total_seconds()

# Drop rows with no lap time
df = df.dropna(subset=["LapTime"])

# Remove pit in/out laps — PitOutTime/PitInTime are non-null on those laps
df = df[df["PitOutTime"].isna()]
df = df[df["PitInTime"].isna()]

# Remove safety car / VSC laps using TrackStatus
df = df[df["TrackStatus"] == 1]

# --- DERIVED FEATURES ---

# Fuel load — F1 cars start with ~110kg and burn ~2.3kg per lap
df["FuelLoad"] = 110 - (df["LapNumber"] * 2.3)
df["FuelLoad"] = df["FuelLoad"].clip(lower=0)

# Race progress (0 to 1) — position within the race, comparable across races of different lengths
race_lengths = df.groupby("Round")["LapNumber"].transform("max")
df["RaceProgress"] = df["LapNumber"] / race_lengths

# Laps remaining in the race
df["LapsToEndOfRace"] = race_lengths - df["LapNumber"]

# Stint length per (Season, Circuit, Compound) — grouped by Season because tyre
# compounds and car characteristics change year-to-year. A SOFT stint at Bahrain
# in 2022 may differ meaningfully from 2024 as cars developed.
stint_maxes = df.groupby(["Season", "Round", "Driver", "Stint"])["TyreLife"].max().reset_index()
stint_maxes = stint_maxes.rename(columns={"TyreLife": "StintMaxTyreLife"})
stint_info = df[["Season", "Round", "Circuit", "Driver", "Stint", "Compound"]].drop_duplicates()
stint_maxes = stint_maxes.merge(stint_info, on=["Season", "Round", "Driver", "Stint"])
median_stint_length = stint_maxes.groupby(["Season", "Circuit", "Compound"])["StintMaxTyreLife"].median().reset_index()
median_stint_length = median_stint_length.rename(columns={"StintMaxTyreLife": "TypicalStintLength"})

df = df.merge(median_stint_length, on=["Season", "Circuit", "Compound"], how="left")

# StintProgress — fraction of a typical stint completed (can exceed 1 if driver overstints)
df["StintProgress"] = df["TyreLife"] / df["TypicalStintLength"]

# StintLapsRemaining — forward-looking tyre headroom (can be negative if overstinting)
df["StintLapsRemaining"] = df["TypicalStintLength"] - df["TyreLife"]

# Drop columns used only for filtering — not useful as model features
df = df.drop(columns=["PitOutTime", "PitInTime", "IsPersonalBest", "IsAccurate", "Deleted", "TrackStatus"], errors="ignore")

# --- WET/DRY SPLIT ---
dry_compounds = ["SOFT", "MEDIUM", "HARD"]
wet_compounds = ["INTERMEDIATE", "WET"]

dry = df[df["Compound"].isin(dry_compounds) & (df["Rainfall"] == 0)].copy()
wet = df[df["Compound"].isin(wet_compounds) | (df["Rainfall"] == 1)].copy()


def remove_outliers(df, label):
    before = len(df)
    # Group by (Season, Round) so outlier thresholds are computed per individual race,
    # not mixing 2022 Bahrain lap times with 2024 Bahrain lap times
    df = df.groupby(["Season", "Round"], group_keys=False).apply(
        lambda g: g[np.abs(g["LapTime"] - g["LapTime"].mean()) < 3 * g["LapTime"].std()]
    )
    print(f"{label} outlier removal: {before - len(df)} laps removed")
    return df


dry = remove_outliers(dry, "Dry")
wet = remove_outliers(wet, "Wet")

dry_path = f"data/processed/laps_{output_suffix}_dry.csv"
wet_path = f"data/processed/laps_{output_suffix}_wet.csv"
dry.to_csv(dry_path, index=False)
wet.to_csv(wet_path, index=False)

print(f"\nDry laps saved: {len(dry)} → {dry_path}")
print(f"Wet laps saved: {len(wet)} → {wet_path}")
if "Season" in dry.columns:
    print(f"\nLaps per season (dry):")
    print(dry.groupby("Season").size().to_string())
