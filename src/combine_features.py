import pandas as pd

BEHAVIOUR = "dataset/behaviour_features.csv"
INTERACTION = "dataset/interaction_features.csv"
OUTPUT = "dataset/final_features.csv"

behaviour = pd.read_csv(BEHAVIOUR)
interaction = pd.read_csv(INTERACTION)

final = pd.merge(
    behaviour,
    interaction,
    on="vehicle_id",
    how="left"
)

final = final.fillna(0)

final.to_csv(OUTPUT, index=False)

print("================================")
print("FINAL FEATURE DATASET CREATED")
print("================================")

print("Vehicles:", len(final))
print("Features:", len(final.columns))

print("\nColumns:")
for column in final.columns:
    print("-", column)

print("\nSaved to:")
print(OUTPUT)