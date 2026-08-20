from ultralytics import YOLO

print("================================")
print("DABAS LABS ROAD RISK AI")
print("VEHICLE TRACKING")
print("================================")

print("Loading YOLO...")

model = YOLO("yolo26n.pt")

print("Starting vehicle tracking...")

results = model.track(
    source="videos/road_test.mp4",
    tracker="bytetrack.yaml",
    save=True,
    conf=0.40,
    persist=True
)

print("================================")
print("Tracking completed!")
print("================================")