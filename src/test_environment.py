import cv2
import numpy as np
import pandas as pd
import sklearn
from ultralytics import YOLO

print("================================")
print("DABAS LABS - ROAD RISK AI")
print("================================")

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nLoading YOLO...")

model = YOLO("yolo26n.pt")

print("YOLO loaded successfully!")
print("\nEnvironment is ready.")