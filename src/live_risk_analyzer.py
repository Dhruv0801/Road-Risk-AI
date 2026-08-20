import cv2
import numpy as np
import pandas as pd
import joblib
import math
import os
import re
import gc
from pathlib import Path

from ultralytics import YOLO
import easyocr


# ==========================================
# DABAS LABS - ROAD RISK AI
# VIDEO ANALYZER
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "road_risk_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "risk_label_encoder.pkl"
YOLO_MODEL = BASE_DIR / "yolo26n.pt"
TEMP_ROOT = Path(os.getenv("TEMP_ROOT", "tmp"))
CAPTURE_FOLDER = (BASE_DIR / TEMP_ROOT / "captured").resolve()
PLATE_FOLDER = CAPTURE_FOLDER / "plates"

MAX_VIDEO_SECONDS = int(os.getenv("MAX_VIDEO_SECONDS", "15"))
FRAME_SAMPLE_STEP = max(1, int(os.getenv("FRAME_SAMPLE_STEP", "2")))

CAPTURE_FOLDER.mkdir(parents=True, exist_ok=True)
PLATE_FOLDER.mkdir(parents=True, exist_ok=True)

risk_model = None
label_encoder = None
yolo = None
reader = None


# ==========================================
# LOAD MODELS
# ==========================================


def load_models():
    global risk_model, label_encoder, yolo, reader

    if risk_model is not None and label_encoder is not None and yolo is not None and reader is not None:
        return {
            "loaded": True,
            "error": None,
        }

    print("Loading Road Risk AI...")

    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        raise FileNotFoundError(f"Model files are missing. Expected {MODEL_PATH} and {ENCODER_PATH}")

    risk_model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    print("Risk model loaded.")

    print("Loading YOLO...")
    yolo = YOLO(str(YOLO_MODEL))
    print("YOLO loaded.")

    print("Loading EasyOCR...")
    reader = easyocr.Reader(["en"], gpu=False)
    print("EasyOCR loaded.")

    return {
        "loaded": True,
        "error": None,
    }


def get_model_status():
    if risk_model is None or label_encoder is None or yolo is None or reader is None:
        return {"loaded": False, "error": "Models not loaded yet"}
    return {"loaded": True, "error": None}


# ==========================================
# VEHICLE CLASSES
# ==========================================

VEHICLE_CLASSES = {

    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"

}


# ==========================================
# OCR CLEANING
# ==========================================

def clean_plate_text(text):

    text = text.upper()

    text = re.sub(
        r"[^A-Z0-9]",
        "",
        text
    )

    return text


# ==========================================
# NUMBER PLATE OCR
# ==========================================

def detect_plate(frame, box, vehicle_id):

    x1, y1, x2, y2 = map(
        int,
        box
    )

    height, width = frame.shape[:2]

    # Keep coordinates inside image
    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(width, x2)
    y2 = min(height, y2)


    vehicle_crop = frame[
        y1:y2,
        x1:x2
    ]


    if vehicle_crop.size == 0:

        return None


    # --------------------------------------
    # Resize vehicle crop
    # --------------------------------------

    vehicle_crop = cv2.resize(
        vehicle_crop,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )


    # --------------------------------------
    # OCR
    # --------------------------------------

    results = reader.readtext(
        vehicle_crop
    )


    best_text = ""

    best_confidence = 0


    for result in results:

        if len(result) < 3:
            continue

        text = result[1]

        confidence = float(
            result[2]
        )

        cleaned = clean_plate_text(
            text
        )


        # Indian plate-like text
        if (
            len(cleaned) >= 5
            and confidence > best_confidence
        ):

            best_text = cleaned

            best_confidence = confidence


    # --------------------------------------
    # Save crop if OCR found something
    # --------------------------------------

    if best_text:

        filename = (
            f"vehicle_{vehicle_id}_"
            f"plate_{best_text}.jpg"
        )

        filepath = os.path.join(
            PLATE_FOLDER,
            filename
        )


        cv2.imwrite(
            filepath,
            vehicle_crop
        )


        return {

            "text":
                best_text,

            "confidence":
                round(
                    best_confidence * 100,
                    2
                ),

            "image":
                filepath

        }


    return None


# ==========================================
# EXPLAIN BEHAVIOUR
# ==========================================

def explain_behavior(

    avg_movement,
    movement_std,
    max_acceleration,
    min_acceleration,
    direction_changes,
    braking_events

):

    reasons = []


    if movement_std > 5:

        reasons.append(
            "Highly variable movement"
        )


    if max_acceleration > 8:

        reasons.append(
            "Rapid acceleration"
        )


    if min_acceleration < -5:

        reasons.append(
            "Sudden braking"
        )


    if direction_changes >= 3:

        reasons.append(
            "Multiple direction changes"
        )


    if braking_events >= 3:

        reasons.append(
            "Repeated braking events"
        )


    if abs(avg_movement) > 10:

        reasons.append(
            "High movement rate"
        )


    if not reasons:

        reasons.append(
            "No strong abnormal behaviour detected"
        )


    return reasons


# ==========================================
# ANALYZE VIDEO
# ==========================================

def analyze_video(video_path):
    load_models()

    print(
        "\n=========================================="
    )

    print(
        "STARTING VIDEO ANALYSIS"
    )

    print(
        "=========================================="
    )


    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        raise ValueError(
            "Could not open video"
        )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps <= 0:

        fps = 30

    max_frames = int(fps * MAX_VIDEO_SECONDS)
    frame_skip = FRAME_SAMPLE_STEP

    history = {}


    frame_number = 0


    # ======================================
    # PROCESS VIDEO
    # ======================================

    while True:

        success, frame = cap.read()


        if not success:

            break

        frame_number += 1

        if frame_number > max_frames:
            break

        if frame_number % frame_skip != 0:
            continue

        results = yolo.track(

            frame,

            persist=True,

            tracker="bytetrack.yaml",

            conf=0.40,

            verbose=False

        )


        result = results[0]


        if result.boxes is None:

            continue


        if result.boxes.id is None:

            continue


        track_ids = (

            result.boxes.id
            .int()
            .cpu()
            .tolist()

        )


        classes = (

            result.boxes.cls
            .int()
            .cpu()
            .tolist()

        )


        boxes = (

            result.boxes.xyxy
            .cpu()
            .tolist()

        )


        # ==================================
        # VEHICLES
        # ==================================

        for vehicle_id, class_id, box in zip(

            track_ids,

            classes,

            boxes

        ):


            if class_id not in VEHICLE_CLASSES:

                continue


            vehicle_type = VEHICLE_CLASSES[
                class_id
            ]


            x1, y1, x2, y2 = box


            center_x = (
                x1 + x2
            ) / 2


            center_y = (
                y1 + y2
            ) / 2


            # --------------------------------
            # Create history
            # --------------------------------

            if vehicle_id not in history:

                history[vehicle_id] = {

                    "type":
                        vehicle_type,

                    "x": [],

                    "y": [],

                    "movement": [],

                    "acceleration": [],

                    "frames": [],

                    "best_frame":
                        None,

                    "best_box":
                        None,

                    "best_score":
                        0

                }


            data = history[
                vehicle_id
            ]


            # --------------------------------
            # Position
            # --------------------------------

            data["x"].append(
                center_x
            )

            data["y"].append(
                center_y
            )

            data["frames"].append(
                frame_number
            )


            # --------------------------------
            # Movement
            # --------------------------------

            if len(
                data["x"]
            ) >= 2:

                old_x = data["x"][-2]
                old_y = data["y"][-2]


                movement = math.sqrt(

                    (center_x - old_x) ** 2

                    +

                    (center_y - old_y) ** 2

                )

            else:

                movement = 0


            data["movement"].append(
                movement
            )


            # --------------------------------
            # Acceleration
            # --------------------------------

            if len(
                data["movement"]
            ) >= 2:

                acceleration = (

                    data["movement"][-1]

                    -

                    data["movement"][-2]

                )

            else:

                acceleration = 0


            data["acceleration"].append(
                acceleration
            )


            # --------------------------------
            # Save strongest movement frame
            # --------------------------------

            if movement > data["best_score"]:

                data["best_score"] = movement

                data["best_frame"] = frame.copy()

                data["best_box"] = box


    cap.release()
    gc.collect()

    print(
        "\nVideo processing completed."
    )

    print(
        "Frames:",
        frame_number
    )

    print(
        "Vehicles:",
        len(history)
    )


    # ======================================
    # VEHICLE RESULTS
    # ======================================

    vehicle_results = []


    for vehicle_id, data in history.items():


        movements = np.array(
            data["movement"],
            dtype=float
        )


        accelerations = np.array(
            data["acceleration"],
            dtype=float
        )


        x_positions = np.array(
            data["x"],
            dtype=float
        )


        if len(movements) == 0:

            continue


        # ==================================
        # FEATURES
        # ==================================

        avg_movement = np.mean(
            movements
        )


        max_movement = np.max(
            movements
        )


        movement_std = np.std(
            movements
        )


        avg_acceleration = np.mean(
            accelerations
        )


        max_acceleration = np.max(
            accelerations
        )


        min_acceleration = np.min(
            accelerations
        )


        # ----------------------------------
        # Lateral movement
        # ----------------------------------

        x_change = np.diff(
            x_positions
        )


        if len(x_change) == 0:

            x_change = np.array([0])


        avg_lateral_movement = np.mean(
            x_change
        )


        max_lateral_movement = np.max(
            x_change
        )


        # ----------------------------------
        # Direction changes
        # ----------------------------------

        direction_change_count = np.sum(

            np.abs(
                np.diff(x_change)
            ) > 5

        )


        # ----------------------------------
        # Sudden movements
        # ----------------------------------

        movement_threshold = np.percentile(

            movements,

            90

        )


        sudden_movement_count = np.sum(

            movements >
            movement_threshold

        )


        # ----------------------------------
        # Braking
        # ----------------------------------

        braking_event_count = np.sum(

            accelerations < 0

        )


        # ----------------------------------
        # Duration
        # ----------------------------------

        frames = data["frames"]


        duration = (

            max(frames) -
            min(frames)

        ) / fps


        # ==================================
        # INTERACTION FEATURES
        # ==================================

        avg_nearest_distance = 0

        min_nearest_distance = 0

        close_vehicle_frames = 0


        # ==================================
        # MODEL INPUT
        # ==================================

        feature_data = pd.DataFrame([{

            "avg_movement":
                avg_movement,

            "max_movement":
                max_movement,

            "movement_std":
                movement_std,

            "avg_acceleration":
                avg_acceleration,

            "max_acceleration":
                max_acceleration,

            "min_acceleration":
                min_acceleration,

            "avg_lateral_movement":
                avg_lateral_movement,

            "max_lateral_movement":
                max_lateral_movement,

            "direction_change_count":
                direction_change_count,

            "sudden_movement_count":
                sudden_movement_count,

            "braking_event_count":
                braking_event_count,

            "duration":
                duration,

            "avg_nearest_distance":
                avg_nearest_distance,

            "min_nearest_distance":
                min_nearest_distance,

            "close_vehicle_frames":
                close_vehicle_frames

        }])


        # ==================================
        # AI PREDICTION
        # ==================================

        prediction = risk_model.predict(
            feature_data
        )[0]


        probabilities = risk_model.predict_proba(
            feature_data
        )[0]


        risk_class = label_encoder.inverse_transform(
            [prediction]
        )[0]


        confidence = float(
            np.max(probabilities)
        )


        # ==================================
        # BEHAVIOUR EXPLANATION
        # ==================================

        reasons = explain_behavior(

            avg_movement,

            movement_std,

            max_acceleration,

            min_acceleration,

            direction_change_count,

            braking_event_count

        )


        # ==================================
        # EVIDENCE
        # ==================================

        evidence_image = None

        plate_result = None


        if risk_class in [

            "RECKLESS-RISK",

            "CRITICAL-RISK"

        ]:

            # OCR is only triggered for severe risk levels to reduce memory and CPU load.


            if data["best_frame"] is not None:

                evidence_filename = (

                    f"vehicle_"
                    f"{vehicle_id}_"
                    f"{risk_class}.jpg"

                )


                evidence_path = os.path.join(

                    CAPTURE_FOLDER,

                    evidence_filename

                )


                evidence_frame = (
                    data["best_frame"].copy()
                )


                # Draw vehicle box

                bx1, by1, bx2, by2 = map(
                    int,
                    data["best_box"]
                )


                cv2.rectangle(

                    evidence_frame,

                    (bx1, by1),

                    (bx2, by2),

                    (0, 0, 255),

                    3

                )


                # Add text

                text = (

                    f"Vehicle #{vehicle_id} | "

                    f"{data['type']} | "

                    f"{risk_class} | "

                    f"{confidence * 100:.1f}%"

                )


                cv2.putText(

                    evidence_frame,

                    text,

                    (20, 40),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.8,

                    (0, 0, 255),

                    2

                )


                cv2.imwrite(

                    evidence_path,

                    evidence_frame

                )


                evidence_image = (
                    evidence_path
                )


                # ==================================
                # NUMBER PLATE OCR
                # ==================================

                plate_result = detect_plate(

                    data["best_frame"],

                    data["best_box"],

                    vehicle_id

                )


        # ==================================
        # RESULT
        # ==================================

        vehicle_results.append({

            "vehicle_id":
                int(vehicle_id),

            "type":
                data["type"],

            "risk_class":
                risk_class,

            "confidence":
                round(
                    confidence * 100,
                    2
                ),

            "reasons":
                reasons,

            "evidence_image":
                evidence_image,

            "number_plate":
                plate_result,

            "features": {

                "avg_movement":
                    round(
                        float(
                            avg_movement
                        ),
                        2
                    ),

                "max_movement":
                    round(
                        float(
                            max_movement
                        ),
                        2
                    ),

                "direction_changes":
                    int(
                        direction_change_count
                    ),

                "braking_events":
                    int(
                        braking_event_count
                    )

            }

        })


    # ======================================
    # FINAL RESULT
    # ======================================

    return {

        "vehicles_detected":
            len(vehicle_results),

        "vehicles":
            vehicle_results

    }