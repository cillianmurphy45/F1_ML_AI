import pandas as pd

results = pd.read_csv("data/processed/per_circuit_results.csv")
importances = pd.read_csv("data/processed/per_circuit_importances.csv")

print("=" * 70)
print(" PER-CIRCUIT MODEL PERFORMANCE (sorted by MAE)")
print("=" * 70)
results_sorted = results.sort_values("MAE").reset_index(drop=True)
print(results_sorted[["Circuit", "MAE", "RMSE", "TestLaps"]].to_string(index=False))
print(f"\nAverage MAE: {results['MAE'].mean():.3f}s  |  Median: {results['MAE'].median():.3f}s")

# --- WHICH FEATURES DOMINATE OVERALL? ---
print("\n" + "=" * 70)
print(" AVERAGE FEATURE IMPORTANCE ACROSS ALL CIRCUITS")
print("=" * 70)
avg_imp = importances.groupby("Feature")["Importance"].mean().sort_values(ascending=False)
print(avg_imp.round(4).to_string())

# --- WHICH FEATURE IS MOST IMPORTANT AT EACH CIRCUIT? ---
print("\n" + "=" * 70)
print(" DOMINANT FEATURE BY CIRCUIT")
print("=" * 70)
top_feature = importances.loc[importances.groupby("Circuit")["Importance"].idxmax()][["Circuit", "Feature", "Importance"]]
top_feature = top_feature.sort_values("Feature")
print(top_feature.to_string(index=False))

# --- CIRCUIT ARCHETYPES: group circuits by what drives them ---
print("\n" + "=" * 70)
print(" CIRCUIT ARCHETYPES (based on dominant feature)")
print("=" * 70)
archetypes = top_feature.groupby("Feature")["Circuit"].apply(list).to_dict()
for feature, circuits in archetypes.items():
    print(f"\n  {feature}-dominant circuits ({len(circuits)}):")
    for c in circuits:
        print(f"    - {c}")

# --- PHYSICS VS NON-PHYSICS FEATURE CONTRIBUTION ---
print("\n" + "=" * 70)
print(" PHYSICS VS CONTEXTUAL FEATURE SHARE PER CIRCUIT")
print("=" * 70)
physics_features = {"TyreLife", "StintProgress", "StintLapsRemaining", "FuelLoad", "Compound", "FreshTyre"}
contextual_features = {"Driver", "Team", "Stint", "TrackTemp"}

summary = []
for circuit, group in importances.groupby("Circuit"):
    phys = group[group["Feature"].isin(physics_features)]["Importance"].sum()
    ctx = group[group["Feature"].isin(contextual_features)]["Importance"].sum()
    summary.append({
        "Circuit": circuit,
        "Physics%": round(phys * 100, 1),
        "Contextual%": round(ctx * 100, 1),
    })

summary_df = pd.DataFrame(summary).sort_values("Physics%", ascending=False)
print(summary_df.to_string(index=False))

avg_physics = summary_df["Physics%"].mean()
avg_ctx = summary_df["Contextual%"].mean()
print(f"\nAverage split across circuits: {avg_physics:.1f}% physics / {avg_ctx:.1f}% contextual")
