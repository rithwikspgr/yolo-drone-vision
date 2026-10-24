from ultralytics import YOLO

# Initialize a fresh Nano model for a balanced, unbiased start
model = YOLO("yolo11n.pt")

# Train the model on the combined clean/weather dataset
model.train(
    data="VisDrone_Weather.yaml", 
    epochs=50, 
    imgsz=640, 
    device="mps",
    project="aerospace_tracking",
    name="visdrone_weather_hardened", 
    batch=8,    
    workers=1   
)