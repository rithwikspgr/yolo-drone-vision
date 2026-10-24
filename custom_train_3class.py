from ultralytics import YOLO

# Load a fresh, unbiased YOLO foundation 
model = YOLO("yolo11n.pt") 

# Train the network strictly on the custom 3-class YAML
model.train(
    data="Custom_3_Class.yaml", 
    epochs=50,          # Standard convergence baseline for a 6,000-image dataset
    imgsz=640,          # Standard network resolution
    device="mps",       # Force hardware acceleration on Apple Silicon
    batch=8,            # Throttle VRAM usage for unified memory stability
    workers=1           # Prevent CPU threading bottlenecks on macOS
)