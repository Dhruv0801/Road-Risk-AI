import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# DABAS LABS - ROAD RISK AI
# RANDOM FOREST TRAINING
# ==========================================

DATASET = "dataset/training_data.csv"

MODEL_FILE = "models/road_risk_model.pkl"
ENCODER_FILE = "models/risk_label_encoder.pkl"


print("==========================================")
print("DABAS LABS - ROAD RISK AI")
print("RANDOM FOREST TRAINING")
print("==========================================")


# ------------------------------------------
# Load dataset
# ------------------------------------------

df = pd.read_csv(DATASET)

print("\nDataset loaded")
print("Vehicles:", len(df))


# ------------------------------------------
# Show class distribution
# ------------------------------------------

print("\nClass distribution:")
print(df["risk_class"].value_counts())


# ------------------------------------------
# Features and target
# ------------------------------------------

X = df.drop(
    columns=[
        "vehicle_id",
        "risk_score",
        "risk_class"
    ]
)

y = df["risk_class"]


# ------------------------------------------
# Encode labels
# ------------------------------------------

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nClasses:")

for number, name in enumerate(encoder.classes_):
    print(number, "=", name)


# ------------------------------------------
# Train/Test split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------
# Create Random Forest
# ------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)


# ------------------------------------------
# Train
# ------------------------------------------

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)

print("Training complete!")


# ------------------------------------------
# Predict
# ------------------------------------------

predictions = model.predict(X_test)


# ------------------------------------------
# Accuracy
# ------------------------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n==========================================")
print("MODEL RESULTS")
print("==========================================")

print(
    "\nAccuracy:",
    round(accuracy * 100, 2),
    "%"
)


# ------------------------------------------
# Classification Report
# ------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=list(range(len(encoder.classes_))),
        target_names=encoder.classes_,
        zero_division=0
    )
)


# ------------------------------------------
# Confusion Matrix
# ------------------------------------------

print("Confusion Matrix:")

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=list(range(len(encoder.classes_)))
)

print(matrix)


# ------------------------------------------
# Feature Importance
# ------------------------------------------

print("\nFeature Importance:")

importance = model.feature_importances_

feature_importance = sorted(
    zip(X.columns, importance),
    key=lambda x: x[1],
    reverse=True
)

for feature, value in feature_importance:

    print(
        f"{feature}: {value:.4f}"
    )


# ------------------------------------------
# Save model
# ------------------------------------------

joblib.dump(
    model,
    MODEL_FILE
)

joblib.dump(
    encoder,
    ENCODER_FILE
)


# ------------------------------------------
# Finished
# ------------------------------------------

print("\n==========================================")
print("MODEL SAVED SUCCESSFULLY")
print("==========================================")

print(
    "Model:",
    MODEL_FILE
)

print(
    "Encoder:",
    ENCODER_FILE
)