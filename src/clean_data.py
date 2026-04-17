import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/laps_2024.csv")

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

# Stint length per (Circuit, Compound) — use the max TyreLife reached per (Round, Driver, Stint)
# then take the median of those maxes per (Circuit, Compound). This tells us how long
# a typical stint on this compound at this circuit tends to be.
stint_maxes = df.groupby(["Round", "Driver", "Stint"])["TyreLife"].max().reset_index()
stint_maxes = stint_maxes.rename(columns={"TyreLife": "StintMaxTyreLife"})
# Attach circuit + compound info by joining back with the main df
stint_info = df[["Round", "Circuit", "Driver", "Stint", "Compound"]].drop_duplicates()
stint_maxes = stint_maxes.merge(stint_info, on=["Round", "Driver", "Stint"])
# Median stint length per (Circuit, Compound)
median_stint_length = stint_maxes.groupby(["Circuit", "Compound"])["StintMaxTyreLife"].median().reset_index()
median_stint_length = median_stint_length.rename(columns={"StintMaxTyreLife": "TypicalStintLength"})

df = df.merge(median_stint_length, on=["Circuit", "Compound"], how="left")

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
    df = df.groupby("Round", group_keys=False).apply(
        lambda g: g[np.abs(g["LapTime"] - g["LapTime"].mean()) < 3 * g["LapTime"].std()]
    )
    print(f"{label} outlier removal: {before - len(df)} laps removed")
    return df


dry = remove_outliers(dry, "Dry")
wet = remove_outliers(wet, "Wet")

dry.to_csv("data/processed/laps_2024_dry.csv", index=False)
wet.to_csv("data/processed/laps_2024_wet.csv", index=False)

print(f"\nDry laps saved: {len(dry)}")
print(f"Wet laps saved: {len(wet)}")
print(f"\nNew columns: {[c for c in dry.columns if c not in ['Season','Round','Circuit','Driver','Team','LapNumber','LapTime','Stint','Compound','TyreLife','FreshTyre','AirTemp','TrackTemp','Rainfall']]}")
print("\nSample of new features:")
print(dry[["LapNumber", "TyreLife", "Compound", "FuelLoad", "RaceProgress", "StintProgress", "StintLapsRemaining", "TypicalStintLength"]].head(5))
