from ultralytics import YOLO

print("================================")
print("DABAS LABS ROAD RISK AI")
print("================================")

print("Loading YOLO...")

model = YOLO("yolo26n.pt")

print("YOLO loaded!")
print("Processing road video...")

model.predict(
    source="videos/road_test.mp4",
    save=True,
    conf=0.40
)

print("================================")
print("Detection completed!")
print("================================")