import pandas as pd

FEATURES_FILE = "dataset/final_features.csv"
LABELS_FILE = "dataset/labeled_behaviour.csv"
OUTPUT_FILE = "dataset/training_data.csv"

# Load files
features = pd.read_csv(FEATURES_FILE)
labels = pd.read_csv(LABELS_FILE)

# We only need vehicle ID + labels from labeled_behaviour
labels = labels[
    ["vehicle_id", "risk_score", "risk_class"]
]

# Combine them
training_data = pd.merge(
    features,
    labels,
    on="vehicle_id",
    how="inner"
)

# Remove missing values
training_data = training_data.fillna(0)

# Save
training_data.to_csv(
    OUTPUT_FILE,
    index=False
)

print("====================================")
print("DABAS LABS ROAD RISK AI")
print("TRAINING DATA CREATED")
print("====================================")

print("Vehicles:", len(training_data))
print("Columns:", len(training_data.columns))

print("\nRisk classes:")
print(training_data["risk_class"].value_counts())

print("\nSaved:")
print(OUTPUT_FILE)