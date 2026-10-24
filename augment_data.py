from ultralytics import YOLO
import albumentations as A
import cv2
import glob

# 1. Load your production model and a test image
model = YOLO("runs/detect/aerospace_tracking/visdrone_50_epochs_v4/weights/best.pt")
image_path = sorted(glob.glob("datasets/VisDrone/images/val/*.jpg"))[0]  # sorted for a repeatable test image

# Load the image for OpenCV
image_bgr = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
img_h, img_w, _ = image_rgb.shape

# 2. Run live inference to detect real targets
results = model.predict(source=image_path, device="mps", conf=0.30)
real_boxes = []
real_classes = []

# Extract the bounding boxes and format them for Albumentations
if len(results[0].boxes) > 0:
    for box in results[0].boxes:
        # .xywhn extracts the Normalized format (x_center, y_center, width, height)
        x_c, y_c, w, h = box.xywhn[0].tolist()
        real_boxes.append([x_c, y_c, w, h])
        
        # Extract the class integer ID
        cls_id = int(box.cls[0].item())
        real_classes.append(cls_id)
else:
    print("No targets found in this image.")
    exit()

# 3. Define the pipeline
transform = A.Compose([
    A.HorizontalFlip(p=1.0), # Forces a left-to-right mirror
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
    A.MotionBlur(blur_limit=7, p=0.5)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# 4. Apply the math to the pixels AND the target coordinates
transformed = transform(image=image_rgb, bboxes=real_boxes, class_labels=real_classes)
transformed_image_bgr = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
new_boxes = transformed['bboxes']

# 5. Draw green tracking boxes on the augmented image using the newly calculated coordinates
for box in new_boxes:
    x_c, y_c, w, h = box
    # Convert the normalized coordinates back to absolute pixels to draw the rectangle
    x1 = int((x_c - w/2) * img_w)
    y1 = int((y_c - h/2) * img_h)
    x2 = int((x_c + w/2) * img_w)
    y2 = int((y_c + h/2) * img_h)
    cv2.rectangle(transformed_image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

# 6. Terminal Math Verification (Looking at the first detected object)
print("\n--- SPATIAL AUGMENTATION MATH (REAL TARGET) ---")
print(f"Original X Center: {real_boxes[0][0]:.3f} (Relative to frame width)")
print(f"New X Center:      {new_boxes[0][0]:.3f} (Mathematically flipped)")
print("-----------------------------------------------\n")

# 7. Display the final result
cv2.imshow("Synthesized Data with Live Tracking", transformed_image_bgr)
cv2.imshow("Original Image", image_bgr)
cv2.waitKey(0)
cv2.destroyAllWindows()