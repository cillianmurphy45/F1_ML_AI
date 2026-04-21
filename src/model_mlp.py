"""
Project 1: MLP for Lap Time Prediction

Goal: Replace the random forest with a neural network (Multi-Layer Perceptron).
      Learn PyTorch fundamentals: tensors, Dataset, DataLoader, nn.Module,
      training loop, loss functions, and regularisation.

Run from the project root:
    python3 src/model_mlp.py
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# ── 1. LOAD & ENCODE DATA ──────────────────────────────────────────────────────
# WHY NOT LABEL ENCODING HERE?
# The random forest used LabelEncoder (assigns integers: Driver A=0, B=1, C=2...).
# Random forests don't care — they split on values, so ordering is irrelevant.
# A neural network DOES care: it treats those integers as real numbers, so
# "Circuit 15" looks 15× larger than "Circuit 1" to the network. That's
# meaningless and causes terrible predictions (epoch 1 loss was 8,131).
#
# Fix: one-hot encoding — each category becomes its own 0/1 column. No
# false ordering imposed. (Project 2 replaces one-hot with learned embeddings,
# which are even more powerful.)

df = pd.read_csv("data/processed/laps_2024_dry.csv")
df["FreshTyre"] = df["FreshTyre"].astype(int)

# pd.get_dummies: one-hot encodes a column and appends the new columns to the df
categorical_cols = ["Driver", "Team", "Circuit", "Compound"]
df = pd.get_dummies(df, columns=categorical_cols)

# Numeric features stay as-is; the one-hot columns are now appended
numeric_features = [
    "Stint", "FreshTyre",
    "TyreLife", "StintProgress", "StintLapsRemaining", "TypicalStintLength",
    "FuelLoad", "TrackTemp",
]
# Collect all one-hot column names that were generated
onehot_features = [c for c in df.columns if any(c.startswith(cat + "_") for cat in categorical_cols)]
features = numeric_features + onehot_features
target = "LapTime"

print(f"Total features after one-hot encoding: {len(features)}")


# ── 2. TRAIN / VALIDATION / TEST SPLIT ────────────────────────────────────────
# The RF script used an 80/20 train/test split.
# Neural networks also need a validation set — it monitors overfitting during
# training WITHOUT touching the test set. Rule: test data is only seen once,
# at the very end.
#
# Split: 70% train | 10% val | 20% test (same temporal logic as RF: last laps
# of each race = test, second-to-last chunk = val, remainder = train)

def temporal_split(df, val_fraction=0.1, test_fraction=0.2):
    train_idx, val_idx, test_idx = [], [], []
    for _, group in df.groupby("Round"):
        group = group.sort_values("LapNumber")
        n = len(group)
        test_cut = int(n * (1 - test_fraction))
        val_cut = int(n * (1 - test_fraction - val_fraction))
        train_idx.extend(group.index[:val_cut])
        val_idx.extend(group.index[val_cut:test_cut])
        test_idx.extend(group.index[test_cut:])
    return (
        df.index.isin(train_idx),
        df.index.isin(val_idx),
        df.index.isin(test_idx),
    )


train_mask, val_mask, test_mask = temporal_split(df)

X_train = df.loc[train_mask, features].values.astype(np.float32)
X_val   = df.loc[val_mask,   features].values.astype(np.float32)
X_test  = df.loc[test_mask,  features].values.astype(np.float32)

y_train = df.loc[train_mask, target].values.astype(np.float32)
y_val   = df.loc[val_mask,   target].values.astype(np.float32)
y_test  = df.loc[test_mask,  target].values.astype(np.float32)

print(f"Train: {len(X_train)} laps | Val: {len(X_val)} laps | Test: {len(X_test)} laps")


# ── 3. FEATURE SCALING ────────────────────────────────────────────────────────
# Neural networks are sensitive to the scale of inputs — a feature ranging 0–110
# (FuelLoad) and one ranging 0–1 (StintProgress) will cause the gradient
# updates to be very uneven. StandardScaler transforms each feature to mean=0,
# std=1. IMPORTANT: fit the scaler only on training data, then apply to val/test.
# Fitting on val/test would leak future information.

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


# ── 4. PYTORCH DATASET ────────────────────────────────────────────────────────
# PyTorch expects data through a Dataset object. A Dataset defines:
#   __len__:     how many samples are in it
#   __getitem__: how to retrieve sample i as (features, label)
#
# A tensor is PyTorch's version of a numpy array — it lives on CPU (or GPU) and
# tracks operations for automatic differentiation (autograd).

class LapDataset(Dataset):
    def __init__(self, X, y):
        # torch.tensor() creates a new tensor from data
        # float32 is required — PyTorch defaults to float32 for model weights
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_dataset = LapDataset(X_train, y_train)
val_dataset   = LapDataset(X_val,   y_val)
test_dataset  = LapDataset(X_test,  y_test)


# ── 5. DATALOADER ─────────────────────────────────────────────────────────────
# A DataLoader wraps a Dataset and handles:
#   - Batching: feeds data in chunks of batch_size rather than one sample at a time
#   - Shuffling: randomises order each epoch (only for training)
#
# Why batch? Training on one sample at a time is too noisy; the whole dataset at
# once is too slow and uses too much memory. A batch of 256 is a common default.

BATCH_SIZE = 256

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# ── 6. MODEL DEFINITION ───────────────────────────────────────────────────────
# An MLP is a stack of Linear layers separated by activation functions.
#
# Linear(in, out): a fully-connected layer — each input connects to each output.
#                  It learns a weight matrix W and bias b, computing: x @ W.T + b
#
# ReLU: Rectified Linear Unit — the most common activation function.
#       f(x) = max(0, x). Without activations, stacking linear layers collapses
#       to a single linear transformation (useless). Activations add non-linearity.
#
# BatchNorm1d: normalises each mini-batch to mean≈0, std≈1. Speeds up training
#              and acts as regularisation.
#
# Dropout(p): randomly zeroes p% of neurons during training. Forces the network
#             to not rely on any single neuron — reduces overfitting.
#
# Architecture: 12 inputs → 128 → 64 → 32 → 1 output (lap time in seconds)

class LapTimeMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # nn.Sequential: a container that runs layers in order
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 1),  # single output: predicted lap time
        )

    def forward(self, x):
        # forward() defines the computation graph for one forward pass.
        # squeeze(-1) removes the last dimension: shape [batch, 1] → [batch]
        return self.net(x).squeeze(-1)


input_dim = X_train.shape[1]  # 8 numeric + one-hot columns
model = LapTimeMLP(input_dim)

# Count model parameters — how many weights does this network have?
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}")


# ── 7. LOSS FUNCTION & OPTIMISER ──────────────────────────────────────────────
# Loss function: measures how wrong the predictions are.
#   MSELoss: Mean Squared Error = mean((pred - actual)^2)
#            Penalises large errors heavily (squared). Standard for regression.
#            Note: MSE loss ≠ MAE metric. We train with MSE, report MAE.
#
# Optimiser: updates the weights to reduce loss.
#   Adam: Adaptive Moment Estimation — the default choice for most tasks.
#         Adjusts the learning rate per-parameter, handles sparse gradients well.
#
# Learning rate (lr): how big each weight update step is.
#   Too high → overshoots minima, training diverges.
#   Too low  → trains very slowly or gets stuck.
#   1e-3 is Adam's typical starting point.

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=6e-4)

# Learning rate scheduler: reduces lr when val loss stops improving.
# "ReduceLROnPlateau" cuts lr by factor=0.5 if val loss hasn't improved for
# patience=5 epochs. This is called "learning rate decay" — fine-tuning as
# training progresses.
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)


# ── 8. TRAINING LOOP ──────────────────────────────────────────────────────────
# One epoch = one full pass through the training data.
# The loop:
#   1. Forward pass: compute predictions
#   2. Compute loss: compare predictions to true values
#   3. Backward pass: compute gradients via backpropagation (autograd)
#   4. Optimiser step: update weights using gradients
#   5. Zero gradients: PyTorch accumulates gradients by default — reset before
#      next batch

EPOCHS = 170

print(f"\nTraining for {EPOCHS} epochs...")
print(f"{'Epoch':>5} | {'Train Loss':>12} | {'Val Loss':>10} | {'Val MAE':>8}")
print("-" * 45)

best_val_mae = float("inf")
best_weights = None

for epoch in range(1, EPOCHS + 1):
    # ── Training phase ──
    model.train()  # enables dropout and batch norm training behaviour
    train_losses = []

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()           # reset gradients from previous batch
        preds = model(X_batch)          # forward pass
        loss = criterion(preds, y_batch)  # compute MSE loss
        loss.backward()                 # backpropagation: compute gradients
        optimizer.step()                # update weights
        train_losses.append(loss.item())

    # ── Validation phase ──
    model.eval()   # disables dropout, uses running stats in batch norm
    val_losses, val_preds_all, val_targets_all = [], [], []

    with torch.no_grad():  # no_grad: don't build computation graph (saves memory)
        for X_batch, y_batch in val_loader:
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            val_losses.append(loss.item())
            val_preds_all.extend(preds.numpy())
            val_targets_all.extend(y_batch.numpy())

    train_loss = np.mean(train_losses)
    val_loss   = np.mean(val_losses)
    val_mae    = mean_absolute_error(val_targets_all, val_preds_all)

    scheduler.step(val_loss)

    # Save the weights that achieved the best validation MAE
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    if epoch % 10 == 0 or epoch == 1:
        print(f"{epoch:>5} | {train_loss:>12.4f} | {val_loss:>10.4f} | {val_mae:>8.3f}s")


# ── 9. TEST EVALUATION ────────────────────────────────────────────────────────
# Load the best weights (not the final epoch — the final epoch may have overfit)
model.load_state_dict(best_weights)
model.eval()

test_preds, test_targets = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        preds = model(X_batch)
        test_preds.extend(preds.numpy())
        test_targets.extend(y_batch.numpy())

test_mae = mean_absolute_error(test_targets, test_preds)

print(f"\n{'─' * 45}")
print(f"  MLP — Test MAE:  {test_mae:.3f} seconds")
print(f"  RF  — Test MAE:  0.720 seconds  (unified RF, same features)")
print(f"  Δ MAE:           {0.720 - test_mae:+.3f} seconds")
print(f"{'─' * 45}")

if test_mae < 0.720:
    print("  MLP beats the random forest.")
else:
    print("  Random forest still ahead — try: more epochs, wider layers, tuned lr.")
