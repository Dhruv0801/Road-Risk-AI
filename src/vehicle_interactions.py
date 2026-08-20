import pandas as pd
import numpy as np

INPUT_FILE = "dataset/vehicle_movement.csv"
OUTPUT_FILE = "dataset/interaction_features.csv"

df = pd.read_csv(INPUT_FILE)

df = df.sort_values(["frame", "vehicle_id"])

results = []

for frame, group in df.groupby("frame"):

    vehicles = group.to_dict("records")

    for vehicle in vehicles:

        vehicle_id = vehicle["vehicle_id"]
        x1 = vehicle["x"]
        y1 = vehicle["y"]

        distances = []

        for other in vehicles:

            if other["vehicle_id"] == vehicle_id:
                continue

            x2 = other["x"]
            y2 = other["y"]

            distance = np.sqrt(
                (x1 - x2) ** 2 +
                (y1 - y2) ** 2
            )

            distances.append(distance)

        if distances:

            nearest_distance = min(distances)

        else:

            nearest_distance = 0

        results.append({
            "vehicle_id": vehicle_id,
            "frame": frame,
            "nearest_vehicle_distance": nearest_distance
        })


interaction_df = pd.DataFrame(results)

# Aggregate per vehicle

features = interaction_df.groupby(
    "vehicle_id"
).agg(
    avg_nearest_distance=(
        "nearest_vehicle_distance",
        "mean"
    ),

    min_nearest_distance=(
        "nearest_vehicle_distance",
        "min"
    ),

    close_vehicle_frames=(
        "nearest_vehicle_distance",
        lambda x: (x < 100).sum()
    )
).reset_index()

features.to_csv(
    OUTPUT_FILE,
    index=False
)

print("================================")
print("INTERACTION FEATURES CREATED")
print("================================")
print("Saved:", OUTPUT_FILE)
print("Vehicles:", len(features))