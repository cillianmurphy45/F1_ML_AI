import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/processed/laps_2024_dry.csv")

df["FreshTyre"] = df["FreshTyre"].astype(int)

categorical_cols = ["Driver", "Team", "Circuit", "Compound"]
for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# Feature set — FuelLoad represents race progression (dropped redundant LapNumber, RaceProgress, LapsToEndOfRace)
features = [
    "Driver", "Team", "Circuit",
    "Stint", "Compound", "FreshTyre",
    "TyreLife", "StintProgress", "StintLapsRemaining", "TypicalStintLength",
    "FuelLoad",
    "TrackTemp",
]
target = "LapTime"

X = df[features]
y = df[target]


def split_by_lap_fraction(df, test_fraction=0.2):
    train_idx, test_idx = [], []
    for _, group in df.groupby("Round"):
        group = group.sort_values("LapNumber")
        cutoff = int(len(group) * (1 - test_fraction))
        train_idx.extend(group.index[:cutoff])
        test_idx.extend(group.index[cutoff:])
    return df.index.isin(train_idx), df.index.isin(test_idx)


train_mask, test_mask = split_by_lap_fraction(df)
X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print(f"Train laps: {len(X_train)}  |  Test laps: {len(X_test)}")

model = RandomForestRegressor(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    n_jobs=-1, random_state=42,
)

print("Training Random Forest (enriched features)...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"\nRandom Forest (Enriched) — Dry Laps")
print(f"MAE:  {mae:.3f} seconds")
print(f"RMSE: {rmse:.3f} seconds")
print(f"\nPrevious RF (original features): MAE 0.688s | RMSE 0.956s")
print(f"Change in MAE: {0.688 - mae:+.3f} seconds")

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nFeature Importances:")
print(importance_df.to_string(index=False))
