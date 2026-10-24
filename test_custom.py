from ultralytics import YOLO
import glob

# Load your custom trained weights
# This points exactly to the file your the CPU generated
model = YOLO("runs/detect/train/weights/best.pt")

# 2. Automatically grab the first test image from the VisDrone dataset
image_list = sorted(glob.glob("datasets/VisDrone/images/val/*.jpg"))  # sorted so "first" is the same image every run
test_image = image_list[0] 
print(f"Testing on aerial image: {test_image}")

# 3. Run inference
# We set conf=0.10 because a 1-epoch model is not very confident yet
results = model.predict(source=test_image, device="mps", conf=0.10)

# 4. Use the built-in visualizer to pop open the image
results[0].show()