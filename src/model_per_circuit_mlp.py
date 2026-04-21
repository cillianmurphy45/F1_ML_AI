"""
Per-Circuit MLP for Lap Time Prediction

Same split logic as model_per_circuit.py (RF), but each circuit gets its own
neural network instead of a random forest. The circuit-identity problem is
removed — each model only sees laps from one circuit, so it can focus entirely
on the within-circuit physics (tyre degradation, fuel load, driver deltas).

Key differences from model_mlp.py (unified):
  - No Circuit column in features (constant per model — useless)
  - Much smaller training data (~800 laps vs 12,000) → smaller network + early stopping
  - One-hot encode per circuit (only compounds/drivers present at that circuit)
  - 70/10/20 split: need val set for early stopping

Run from the project root:
    python3 src/model_per_circuit_mlp.py
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# ── REPRODUCIBILITY ───────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)


# ── DATA LOADING ──────────────────────────────────────────────────────────────
df = pd.read_csv("data/processed/laps_2022_2025_dry.csv")
df["FreshTyre"] = df["FreshTyre"].astype(int)

# Season is treated as a categorical — lets the model learn the year-to-year
# car performance offset (2022 cars were slower than 2025) without conflating
# it with within-season lap time physics.
numeric_features = [
    "Stint", "FreshTyre",
    "TyreLife", "StintProgress", "StintLapsRemaining",
    "FuelLoad", "TrackTemp",
]
categorical_cols = ["Season", "Driver", "Team", "Compound"]
target = "LapTime"


# ── DATASET CLASS ─────────────────────────────────────────────────────────────
class LapDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── MODEL ─────────────────────────────────────────────────────────────────────
# Smaller than the unified MLP — each circuit has ~800 train laps, not 12,000.
# A large network on small data will overfit immediately. Rule of thumb: reduce
# capacity when data is small.
#
# Architecture: input → 64 → 32 → 16 → 1
# More dropout (0.3) for extra regularisation given the small dataset.

class PerCircuitMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ── TRAINING FUNCTION ─────────────────────────────────────────────────────────
# Encapsulated as a function so it can be called cleanly per circuit.
#
# Early stopping: if val MAE doesn't improve for `patience` epochs, stop.
# This is essential for small datasets — without it, the network will eventually
# memorise the training laps and val MAE will climb back up.

def train_circuit_model(X_train, y_train, X_val, y_val,
                        max_epochs=600, patience=40, batch_size=32):
    x_scaler = StandardScaler()
    X_train = x_scaler.fit_transform(X_train)
    X_val   = x_scaler.transform(X_val)

    # Normalise the target too. Without this, the network starts predicting ~0
    # when actual lap times are 85–120 seconds — initial MSE ~8,100. That's a
    # much harder optimisation problem than predicting normalised deviations
    # in the range [-3, +3]. Fit only on training targets to avoid leakage.
    y_mean = y_train.mean()
    y_std  = y_train.std()
    y_train_scaled = (y_train - y_mean) / y_std
    y_val_scaled   = (y_val   - y_mean) / y_std

    train_loader = DataLoader(
        LapDataset(X_train, y_train_scaled), batch_size=batch_size, shuffle=True,
        drop_last=True,  # BatchNorm1d requires >1 sample per batch
    )
    val_loader = DataLoader(
        LapDataset(X_val, y_val_scaled), batch_size=batch_size, shuffle=False
    )

    model = PerCircuitMLP(input_dim=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=15
    )

    best_val_mae = float("inf")
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        # Training
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                val_preds.extend(model(X_batch).numpy())
                val_targets.extend(y_batch.numpy())

        # MAE in normalised space — used only for early stopping decisions
        val_mae = mean_absolute_error(val_targets, val_preds)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break  # early stopping triggered

    model.load_state_dict(best_weights)
    return model, x_scaler, y_mean, y_std, epoch  # epoch = when training stopped


def predict(model, x_scaler, y_mean, y_std, X):
    model.eval()
    X_scaled = x_scaler.transform(X)
    with torch.no_grad():
        preds_scaled = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    # Inverse-transform: convert normalised predictions back to seconds
    return preds_scaled * y_std + y_mean


# ── PER-CIRCUIT TRAINING LOOP ─────────────────────────────────────────────────
circuits = sorted(df["Circuit"].unique())
print(f"Training per-circuit MLP on {len(circuits)} circuits...\n")
print(f"{'Circuit':<30} {'Train':>6} {'Test':>6} {'MLP MAE':>9} {'RF MAE':>8} {'Stopped':>8}")
print("─" * 75)

# RF baseline results for comparison (from per_circuit_results.csv)
try:
    rf_results = pd.read_csv("data/processed/per_circuit_results.csv")
    rf_mae_lookup = dict(zip(rf_results["Circuit"], rf_results["MAE"]))
except FileNotFoundError:
    rf_mae_lookup = {}

mlp_results = []

for circuit in circuits:
    circuit_df = df[df["Circuit"] == circuit].copy()

    # One-hot encode within this circuit — only categories present here get columns.
    # This keeps the input dimension small and avoids empty columns for drivers
    # who didn't race at this circuit.
    circuit_df = pd.get_dummies(circuit_df, columns=categorical_cols)
    onehot_features = [
        c for c in circuit_df.columns
        if any(c.startswith(cat + "_") for cat in categorical_cols)
    ]
    features = numeric_features + onehot_features

    # Drop rows with any NaN in features or target — some laps missing weather data
    circuit_df = circuit_df.dropna(subset=features + [target])

    # Sort by lap number — temporal split (same as RF script)
    circuit_df = circuit_df.sort_values("LapNumber").reset_index(drop=True)
    n = len(circuit_df)
    test_cut = int(n * 0.80)
    val_cut  = int(n * 0.70)

    if val_cut < 30 or (test_cut - val_cut) < 10 or (n - test_cut) < 10:
        print(f"  {circuit:<28} skipped (too few laps: {n})")
        continue

    train = circuit_df.iloc[:val_cut]
    val   = circuit_df.iloc[val_cut:test_cut]
    test  = circuit_df.iloc[test_cut:]

    X_train = train[features].values.astype(np.float32)
    y_train = train[target].values.astype(np.float32)
    X_val   = val[features].values.astype(np.float32)
    y_val   = val[target].values.astype(np.float32)
    X_test  = test[features].values.astype(np.float32)
    y_test  = test[target].values.astype(np.float32)

    model, x_scaler, y_mean, y_std, stopped_epoch = train_circuit_model(
        X_train, y_train, X_val, y_val
    )

    y_pred = predict(model, x_scaler, y_mean, y_std, X_test)
    mae = mean_absolute_error(y_test, y_pred)

    rf_mae = rf_mae_lookup.get(circuit, float("nan"))
    delta = rf_mae - mae if not np.isnan(rf_mae) else float("nan")
    delta_str = f"{delta:+.3f}s" if not np.isnan(delta) else "  n/a"

    print(f"  {circuit:<28} {len(train):>6} {len(test):>6}  {mae:.3f}s  {rf_mae:.3f}s  ep={stopped_epoch:>3}  ({delta_str})")

    mlp_results.append({
        "Circuit": circuit,
        "TrainLaps": len(train),
        "TestLaps": len(test),
        "MLP_MAE": round(mae, 3),
        "RF_MAE": round(rf_mae, 3) if not np.isnan(rf_mae) else None,
        "StoppedEpoch": stopped_epoch,
    })


# ── AGGREGATE RESULTS ─────────────────────────────────────────────────────────
results_df = pd.DataFrame(mlp_results).sort_values("MLP_MAE")
results_df.to_csv("data/processed/per_circuit_mlp_results.csv", index=False)

avg_mlp_mae = results_df["MLP_MAE"].mean()
avg_rf_mae  = results_df["RF_MAE"].dropna().mean()

mlp_wins = (results_df["MLP_MAE"] < results_df["RF_MAE"]).sum()
rf_wins  = (results_df["RF_MAE"]  < results_df["MLP_MAE"]).sum()

print(f"\n{'='*75}")
print(f"  Avg MLP MAE (per-circuit): {avg_mlp_mae:.3f}s")
print(f"  Avg RF  MAE (per-circuit): {avg_rf_mae:.3f}s   (target to beat)")
print(f"  Unified RF MAE:            0.720s")
print(f"\n  MLP beats RF at {mlp_wins}/{len(results_df)} circuits")
print(f"  RF  beats MLP at {rf_wins}/{len(results_df)} circuits")
print(f"\n  Best:  {results_df.iloc[0]['Circuit']} ({results_df.iloc[0]['MLP_MAE']}s)")
print(f"  Worst: {results_df.iloc[-1]['Circuit']} ({results_df.iloc[-1]['MLP_MAE']}s)")
print(f"\n  Saved: data/processed/per_circuit_mlp_results.csv")
