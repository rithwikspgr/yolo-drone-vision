from ultralytics import YOLO
import glob

Epoch_50_model = "runs/detect/aerospace_tracking/visdrone_50_epochs_v4/weights/best.pt"
model = YOLO(Epoch_50_model)

test_images = sorted(glob.glob("datasets/VisDrone_Augmented/images/*.jpg"))[:50]

results = model.predict(
    source = test_images,
    device = "mps",
    conf = 0.4
)

for result in results:
    print(result.boxes.data)