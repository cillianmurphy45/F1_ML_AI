import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/laps_2024.csv")

print("=== SHAPE ===")
print(f"{df.shape[0]} rows, {df.shape[1]} columns\n")

print("=== COLUMNS & TYPES ===")
print(df.dtypes, "\n")

print("=== MISSING VALUES ===")
missing = df.isnull().sum()
print(missing[missing > 0], "\n")

print("=== LAP TIME SAMPLE ===")
print(df["LapTime"].head(10), "\n")

print("=== COMPOUND BREAKDOWN ===")
print(df["Compound"].value_counts(), "\n")

print("=== TYRE LIFE RANGE ===")
print(df["TyreLife"].describe(), "\n")

print("=== CIRCUITS ===")
print(df["Circuit"].unique(), "\n")

print("=== DRIVERS ===")
print(sorted(df["Driver"].unique()), "\n")
