import pandas as pd
import numpy as np

# ==========================================
# DABAS LABS - ROAD RISK AI
# RISK LABEL GENERATION
# ==========================================

INPUT_FILE = "dataset/behaviour_features.csv"
OUTPUT_FILE = "dataset/labeled_behaviour.csv"

print("==========================================")
print("DABAS LABS - ROAD RISK AI")
print("RISK LABEL GENERATION")
print("==========================================")

# Load feature data
df = pd.read_csv(INPUT_FILE)

print("\nVehicles loaded:", len(df))


# ------------------------------------------
# Calculate percentile thresholds
# ------------------------------------------

movement_high = df["avg_movement"].quantile(0.75)
movement_extreme = df["avg_movement"].quantile(0.90)

acceleration_high = df["max_acceleration"].quantile(0.75)
acceleration_extreme = df["max_acceleration"].quantile(0.90)

lateral_high = df["max_lateral_movement"].abs().quantile(0.75)
lateral_extreme = df["max_lateral_movement"].abs().quantile(0.90)

direction_high = df["direction_change_count"].quantile(0.75)
direction_extreme = df["direction_change_count"].quantile(0.90)

sudden_high = df["sudden_movement_count"].quantile(0.75)
sudden_extreme = df["sudden_movement_count"].quantile(0.90)

braking_high = df["braking_event_count"].quantile(0.75)
braking_extreme = df["braking_event_count"].quantile(0.90)


# ------------------------------------------
# Risk score function
# ------------------------------------------

def calculate_risk(row):

    score = 0

    # --------------------------------------
    # Movement
    # --------------------------------------

    if row["avg_movement"] >= movement_extreme:
        score += 3

    elif row["avg_movement"] >= movement_high:
        score += 1


    # --------------------------------------
    # Acceleration
    # --------------------------------------

    if row["max_acceleration"] >= acceleration_extreme:
        score += 3

    elif row["max_acceleration"] >= acceleration_high:
        score += 1


    # --------------------------------------
    # Lateral movement
    # --------------------------------------

    lateral = abs(row["max_lateral_movement"])

    if lateral >= lateral_extreme:
        score += 3

    elif lateral >= lateral_high:
        score += 1


    # --------------------------------------
    # Direction changes
    # --------------------------------------

    if row["direction_change_count"] >= direction_extreme:
        score += 3

    elif row["direction_change_count"] >= direction_high:
        score += 1


    # --------------------------------------
    # Sudden movements
    # --------------------------------------

    if row["sudden_movement_count"] >= sudden_extreme:
        score += 3

    elif row["sudden_movement_count"] >= sudden_high:
        score += 1


    # --------------------------------------
    # Braking
    # --------------------------------------

    if row["braking_event_count"] >= braking_extreme:
        score += 3

    elif row["braking_event_count"] >= braking_high:
        score += 1


    return score


# Calculate scores

df["risk_score"] = df.apply(
    calculate_risk,
    axis=1
)


# ------------------------------------------
# Convert score to risk category
# ------------------------------------------

def classify_risk(score):

    if score <= 3:
        return "NORMAL"

    elif score <= 7:
        return "AGGRESSIVE"

    elif score <= 12:
        return "RECKLESS-RISK"

    else:
        return "CRITICAL-RISK"


df["risk_class"] = df["risk_score"].apply(
    classify_risk
)


# ------------------------------------------
# Save
# ------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------
# Display results
# ------------------------------------------

print("\n==========================================")
print("RISK LABELING COMPLETE")
print("==========================================")

print("\nRisk distribution:")

print(
    df["risk_class"].value_counts()
)

print("\nAverage risk score:")

print(
    df["risk_score"].mean()
)

print("\nOutput saved to:")

print(OUTPUT_FILE)