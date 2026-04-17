import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

df = pd.read_csv("data/processed/laps_2024_dry.csv")

df["FreshTyre"] = df["FreshTyre"].astype(int)

# --- FEATURE ENCODING ---
# One-hot encode categoricals — linear regression needs this because LabelEncoder
# assigns arbitrary integers that imply a false ordering (Bahrain=0, Saudi=1 is meaningless)
# One-hot gives each category its own binary column so the model treats them independently
categorical_cols = ["Driver", "Team", "Circuit", "Compound"]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# --- FEATURES & TARGET ---
# Finalised feature set — FuelLoad, AirTemp, Rainfall removed after correlation analysis
base_features = ["LapNumber", "Stint", "TyreLife", "FreshTyre", "TrackTemp"]
encoded_features = [c for c in df.columns if any(c.startswith(p + "_") for p in categorical_cols)]
features = base_features + encoded_features
target = "LapTime"

X = df[features]
y = df[target]

# --- TRAIN / TEST SPLIT — last 20% of laps per circuit ---
# Holds out the final portion of each race so the model trains on early laps
# and predicts late-race laps. Every circuit appears in both train and test,
# avoiding the problem of predicting at completely unseen tracks.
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

# --- TRAIN ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- EVALUATE ---
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"\nBaseline Linear Regression — Dry Laps (corrected dataset)")
print(f"MAE:  {mae:.3f} seconds")
print(f"RMSE: {rmse:.3f} seconds")

# Show top 10 most impactful coefficients (excluding the many one-hot columns)
coef_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
}).sort_values("Coefficient", key=abs, ascending=False)

print("\nTop 10 Feature Coefficients (sorted by absolute impact):")
print(coef_df.head(10).to_string(index=False))
