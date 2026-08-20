import pandas as pd
import numpy as np
import os

# ==========================================
# DABAS LABS - ROAD RISK AI
# FEATURE ENGINEERING
# ==========================================

INPUT_FILE = "dataset/vehicle_movement.csv"
OUTPUT_FILE = "dataset/behaviour_features.csv"

print("========================================")
print("DABAS LABS - ROAD RISK AI")
print("FEATURE ENGINEERING")
print("========================================")

# Load raw movement data
df = pd.read_csv(INPUT_FILE)

print("\nRows loaded:", len(df))
print("Vehicles found:", df["vehicle_id"].nunique())

# Sort properly
df = df.sort_values(
    ["vehicle_id", "frame"]
).reset_index(drop=True)


# ------------------------------------------
# 1. Movement change
# ------------------------------------------

df["movement_change"] = (
    df.groupby("vehicle_id")["movement"]
    .diff()
    .fillna(0)
)


# ------------------------------------------
# 2. Acceleration proxy
# ------------------------------------------

df["acceleration_proxy"] = (
    df.groupby("vehicle_id")["movement"]
    .diff()
    .fillna(0)
)


# ------------------------------------------
# 3. Lateral movement
# ------------------------------------------

df["x_change"] = (
    df.groupby("vehicle_id")["x"]
    .diff()
    .fillna(0)
)

df["y_change"] = (
    df.groupby("vehicle_id")["y"]
    .diff()
    .fillna(0)
)


# ------------------------------------------
# 4. Direction change
# ------------------------------------------

df["direction_change"] = (
    df.groupby("vehicle_id")["x_change"]
    .diff()
    .fillna(0)
)


# ------------------------------------------
# 5. Sudden movement
# ------------------------------------------

movement_threshold = df["movement"].quantile(0.90)

df["sudden_movement"] = (
    df["movement"] > movement_threshold
).astype(int)


# ------------------------------------------
# 6. Sudden braking proxy
# ------------------------------------------

df["braking_proxy"] = (
    df["acceleration_proxy"] < 0
).astype(int)


# ------------------------------------------
# 7. Aggregate vehicle behaviour
# ------------------------------------------

features = df.groupby("vehicle_id").agg(

    avg_movement=("movement", "mean"),

    max_movement=("movement", "max"),

    movement_std=("movement", "std"),

    avg_acceleration=("acceleration_proxy", "mean"),

    max_acceleration=("acceleration_proxy", "max"),

    min_acceleration=("acceleration_proxy", "min"),

    avg_lateral_movement=("x_change", "mean"),

    max_lateral_movement=("x_change", "max"),

    direction_change_count=(
        "direction_change",
        lambda x: np.sum(np.abs(x) > 5)
    ),

    sudden_movement_count=(
        "sudden_movement",
        "sum"
    ),

    braking_event_count=(
        "braking_proxy",
        "sum"
    ),

    duration=("time", lambda x: x.max() - x.min())

).reset_index()


# Replace NaN values
features = features.fillna(0)


# ------------------------------------------
# 8. Save
# ------------------------------------------

features.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========================================")
print("FEATURE ENGINEERING COMPLETE")
print("========================================")

print("\nOutput:")
print(OUTPUT_FILE)

print("\nFeature columns:")

for column in features.columns:
    print("-", column)

print("\nVehicles processed:", len(features))