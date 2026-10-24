from ultralytics import YOLO
import glob

model = YOLO("runs/detect/aerospace_tracking/visdrone_50_epochs_v4/weights/best.pt")  # custom (EPOCH 50) model

# The crosshair is the centre of the frame. It is set per image inside the loop,
# because .xywh returns pixels in the ORIGINAL image size (VisDrone val is 1920x1080),
# not the 640x640 size the network resizes to.

image_files = sorted(glob.glob("datasets/VisDrone/images/val/*.jpg"))  # sorted for a repeatable test image
test_image = image_files[0]  # Grab the first image for testing
results = model.predict(source=test_image, device="mps", conf=0.30)

for result in results:
    # Ensure at least one target is detected to avoid crashing
    if len(result.boxes) > 0:
        # Grab the first box (YOLO auto-sorts by highest confidence)
        best_box = result.boxes[0]

        # Crosshair = centre of the original frame (orig_shape is (height, width))
        img_h, img_w = result.orig_shape
        frame_center_x, frame_center_y = img_w / 2, img_h / 2

        # Extract xywh (x_center, y_center, width, height)
        x_c, y_c, w, h = best_box.xywh[0].tolist()

        # Calculate actuation error
        yaw_error = x_c - frame_center_x
        pitch_error = frame_center_y - y_c  # Inverted because Y=0 is the top of the image

        print(f"\n--- FLIGHT CONTROLLER INPUT ---")
        print(f"LOCKED | Target Center: ({x_c:.1f}, {y_c:.1f})")
        print(f"TELEMETRY | Yaw Delta: {yaw_error:.1f}px | Pitch Delta: {pitch_error:.1f}px")
        print(f"-------------------------------\n")