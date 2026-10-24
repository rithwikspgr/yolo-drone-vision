from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# Execute the deep training loop locally
model.train(
    data="VisDrone.yaml", 
    epochs=50, 
    imgsz=640, 
    device="mps",
    project="aerospace_tracking",
    name="visdrone_50_epochs_v4", # Renamed to prevent merging with the aborted run
    batch=8,    # Hard limit on how many images enter the RAM simultaneously
    workers=1
    )