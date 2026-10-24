from ultralytics import YOLO

model = YOLO("runs/detect/aerospace_tracking/visdrone_weather_hardened/weights/best.pt")

# Export to ONNX format for embedded deployment
# dynamic=True allows the drone to feed it different camera resolutions on the fly
# simplify=True mathematically fuses network layers to maximize edge inference speed
export_path = model.export(format="onnx", dynamic=True, simplify=True)

print(f"Export complete. Edge model saved to: {export_path}")