from ultralytics import YOLO

# Load the custom 3-class model from the completed training run
model = YOLO("runs/detect/train-2/weights/best.pt")

# Compile the hardware-agnostic ONNX graph
model.export(
    format="onnx",
    dynamic=True,   # Unlocks rigid 640x640 dimensions for varying drone camera resolutions
    simplify=True   # Fuses network layers mathematically for edge computing speed
)