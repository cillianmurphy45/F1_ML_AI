import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/processed/laps_2024_dry.csv")
df["FreshTyre"] = df["FreshTyre"].astype(int)

# Encode driver/team/compound (circuit not needed — it's constant per model)
for col in ["Driver", "Team", "Compound"]:
    df[col] = LabelEncoder().fit_transform(df[col])

# Feature set — no Circuit (constant per model)
# Also drop TypicalStintLength since within a circuit it's just a function of Compound
features = [
    "Driver", "Team",
    "Stint", "Compound", "FreshTyre",
    "TyreLife", "StintProgress", "StintLapsRemaining",
    "FuelLoad",
    "TrackTemp",
]
target = "LapTime"

results = []
importance_rows = []

circuits = sorted(df["Circuit"].unique())
print(f"Training per-circuit Random Forest on {len(circuits)} circuits...\n")

for circuit in circuits:
    circuit_df = df[df["Circuit"] == circuit].copy().reset_index(drop=True)

    # 80/20 split on LapNumber within this circuit
    circuit_df = circuit_df.sort_values("LapNumber").reset_index(drop=True)
    cutoff = int(len(circuit_df) * 0.8)
    train = circuit_df.iloc[:cutoff]
    test = circuit_df.iloc[cutoff:]

    if len(train) < 50 or len(test) < 10:
        print(f"  {circuit}: skipped (too few laps)")
        continue

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    model = RandomForestRegressor(
        n_estimators=200, max_depth=None, min_samples_leaf=3,
        n_jobs=-1, random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    # Top 3 features
    imp = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
    top3 = ", ".join(f"{f}({i:.2f})" for f, i in imp[:3])

    results.append({
        "Circuit": circuit,
        "TrainLaps": len(train),
        "TestLaps": len(test),
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "Top3Features": top3,
    })

    # Store full importances for later analysis
    for f, i in imp:
        importance_rows.append({"Circuit": circuit, "Feature": f, "Importance": round(i, 4)})

    print(f"  {circuit}: MAE={mae:.3f}s  top: {top3}")

# --- AGGREGATE ---
results_df = pd.DataFrame(results).sort_values("MAE")
importance_df = pd.DataFrame(importance_rows)

results_df.to_csv("data/processed/per_circuit_results.csv", index=False)
importance_df.to_csv("data/processed/per_circuit_importances.csv", index=False)

avg_mae = results_df["MAE"].mean()
print(f"\n{'='*50}")
print(f"Average per-circuit MAE: {avg_mae:.3f} seconds")
print(f"Unified RF (enriched) MAE: 0.720 seconds")
print(f"Best-performing circuit:  {results_df.iloc[0]['Circuit']} ({results_df.iloc[0]['MAE']}s)")
print(f"Worst-performing circuit: {results_df.iloc[-1]['Circuit']} ({results_df.iloc[-1]['MAE']}s)")

print(f"\nSaved: data/processed/per_circuit_results.csv")
print(f"Saved: data/processed/per_circuit_importances.csv")
