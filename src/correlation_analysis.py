import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def analyse(path, label):
    df = pd.read_csv(path)

    for col in ["Driver", "Team", "Circuit", "Compound"]:
        df[col] = LabelEncoder().fit_transform(df[col])
    df["FreshTyre"] = df["FreshTyre"].astype(int)

    # Drop Rainfall from dry (all zeros, no signal) and FuelLoad (redundant with LapNumber)
    drop_cols = ["FuelLoad", "Season", "Round"]
    if label == "DRY":
        drop_cols.append("Rainfall")

    features = [c for c in [
        "Driver", "Team", "Circuit",
        "LapNumber", "Stint",
        "Compound", "TyreLife", "FreshTyre",
        "AirTemp", "TrackTemp", "Rainfall",
        "LapTime",
    ] if c in df.columns and c not in drop_cols]

    df_corr = df[features]

    print(f"\n{'='*50}")
    print(f"  {label} DATASET — {len(df)} laps")
    print(f"{'='*50}")

    print("\n--- Correlation with LapTime ---")
    target_corr = df_corr.corr()["LapTime"].drop("LapTime").sort_values(key=abs, ascending=False)
    print(target_corr.round(3).to_string())

    print("\n--- Feature-Feature Correlations (|r| > 0.7) ---")
    corr_matrix = df_corr.drop(columns="LapTime").corr()
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if abs(r) > 0.7:
                pairs.append((cols[i], cols[j], round(r, 3)))

    if pairs:
        for a, b, r in sorted(pairs, key=lambda x: abs(x[2]), reverse=True):
            print(f"  {a} <-> {b}: r = {r}")
    else:
        print("  No pairs with |r| > 0.7 found")


analyse("data/processed/laps_2024_dry.csv", "DRY")
analyse("data/processed/laps_2024_wet.csv", "WET")
