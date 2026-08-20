from ultralytics import YOLO
import cv2
import csv
import os
import math

# ==========================================
# DABAS LABS - ROAD RISK AI
# VEHICLE MOVEMENT DATA EXTRACTION
# ==========================================

VIDEO_PATH = "videos/road_test.mp4"
OUTPUT_PATH = "dataset/vehicle_movement.csv"

# Create dataset folder if it doesn't exist
os.makedirs("dataset", exist_ok=True)

# Load YOLO
print("Loading YOLO...")
model = YOLO("yolo26n.pt")

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

print("Video FPS:", fps)

# Vehicle classes in COCO
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

vehicle_classes = [2, 3, 5, 7]

# Store previous positions
previous_positions = {}

# Open CSV
with open(OUTPUT_PATH, "w", newline="") as csvfile:

    writer = csv.writer(csvfile)

    writer.writerow([
        "vehicle_id",
        "frame",
        "time",
        "x",
        "y",
        "width",
        "height",
        "movement"
    ])

    frame_number = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        # Run tracking
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.40,
            verbose=False
        )

        result = results[0]

        if result.boxes is None:
            continue

        boxes = result.boxes

        if boxes.id is None:
            continue

        track_ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        current_time = frame_number / fps

        for track_id, class_id, box in zip(
            track_ids,
            classes,
            coordinates
        ):

            # Ignore non-vehicles
            if class_id not in vehicle_classes:
                continue

            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1

            # Center of vehicle
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            movement = 0

            # Calculate movement from previous frame
            if track_id in previous_positions:

                old_x, old_y = previous_positions[track_id]

                movement = math.sqrt(
                    (center_x - old_x) ** 2 +
                    (center_y - old_y) ** 2
                )

            # Save current position
            previous_positions[track_id] = (
                center_x,
                center_y
            )

            # Write to CSV
            writer.writerow([
                track_id,
                frame_number,
                round(current_time, 3),
                round(center_x, 2),
                round(center_y, 2),
                round(width, 2),
                round(height, 2),
                round(movement, 2)
            ])

cap.release()

print("\n================================")
print("MOVEMENT EXTRACTION COMPLETE")
print("================================")
print("Saved to:")
print(OUTPUT_PATH)