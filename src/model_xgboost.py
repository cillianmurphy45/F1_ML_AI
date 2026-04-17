import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/processed/laps_2024_dry.csv")

df["FreshTyre"] = df["FreshTyre"].astype(int)

categorical_cols = ["Driver", "Team", "Circuit", "Compound"]
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

features = [
    "Driver", "Team", "Circuit",
    "LapNumber", "Stint",
    "Compound", "TyreLife", "FreshTyre",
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

# XGBoost builds trees sequentially — each tree corrects the errors of the previous one
# learning_rate: how much each tree contributes (lower = more conservative, needs more trees)
# n_estimators: number of trees to build
# max_depth: how deep each tree can grow (deeper = more complex patterns, risk of overfitting)
# subsample: fraction of training data used per tree (adds randomness, reduces overfitting)
# colsample_bytree: fraction of features used per tree (same idea)
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=1,
    verbosity=0,
)

print("Training XGBoost...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"\nXGBoost — Dry Laps")
print(f"MAE:  {mae:.3f} seconds")
print(f"RMSE: {rmse:.3f} seconds")
print(f"\nLinear Regression: MAE 0.797s | RMSE 1.085s")
print(f"Random Forest:     MAE 0.688s | RMSE 0.956s")
print(f"Improvement over RF in MAE: {0.688 - mae:+.3f} seconds")

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nFeature Importances:")
print(importance_df.to_string(index=False))
