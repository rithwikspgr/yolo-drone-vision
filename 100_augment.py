import albumentations as A
import cv2
import glob
import os

# 1. Setup Input and Output Directories
INPUT_IMAGES = "datasets/VisDrone/images/train/"
INPUT_LABELS = "datasets/VisDrone/labels/train/"

OUTPUT_IMAGES = "datasets/VisDrone_Augmented/images/"
OUTPUT_LABELS = "datasets/VisDrone_Augmented/labels/"

# Ensure the new directories exist before writing
os.makedirs(OUTPUT_IMAGES, exist_ok=True)
os.makedirs(OUTPUT_LABELS, exist_ok=True)

# 2. Define the Aerospace Weather & Spatial Pipeline
transform = A.Compose([
    A.HorizontalFlip(p=0.5), # 50% chance to mirror the image
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.MotionBlur(blur_limit=7, p=0.4), # High-speed drone movement
    A.RandomRain(drop_length=20, p=0.2), # Simulates rain distortion
    A.RandomFog(fog_coef_lower=0.3, fog_coef_upper=0.5, p=0.2) # High-altitude cloud cover
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# 3. The Mass-Generation Loop (Capped at 100 for testing)
image_paths = sorted(glob.glob(f"{INPUT_IMAGES}*.jpg"))[:100]
print(f"Initiating pipeline for {len(image_paths)} files...")

written = 0
failed = 0

for img_path in image_paths:
    # Extract filename (e.g., '0000137_02220_d_0000163')
    filename = os.path.basename(img_path).replace('.jpg', '')
    label_path = os.path.join(INPUT_LABELS, f"{filename}.txt")
    
    # Skip if the image has no corresponding answer key
    if not os.path.exists(label_path):
        continue

    # Load Image
    image = cv2.imread(img_path)
    if image is None:
        failed += 1  # unreadable or corrupt image file
        continue
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Load and Parse the YOLO .txt Label File
    boxes = []
    classes = []
    with open(label_path, 'r') as file:
        for line in file.readlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                # x_center, y_center, width, height
                x_c, y_c, w, h = map(float, parts[1:])

                # Clip the box to the image edges. Some VisDrone labels sit a hair
                # outside [0, 1] after float rounding, and Albumentations rejects them.
                EPS = 1e-6
                x1, y1 = max(EPS, x_c - w / 2), max(EPS, y_c - h / 2)
                x2, y2 = min(1 - EPS, x_c + w / 2), min(1 - EPS, y_c + h / 2)
                if x2 <= x1 or y2 <= y1:
                    continue  # nothing left of this box after clipping
                x_c, y_c, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1

                boxes.append([x_c, y_c, w, h])
                classes.append(cls_id)

    # Apply transformations (skip if the image is empty of targets)
    if len(boxes) > 0:
        try:
            # The math engine executes here
            transformed = transform(image=image, bboxes=boxes, class_labels=classes)
            
            # Save the new artificially degraded image
            new_image_bgr = cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR)
            new_img_out = os.path.join(OUTPUT_IMAGES, f"{filename}_aug.jpg")
            cv2.imwrite(new_img_out, new_image_bgr)
            
            # Save the new mathematically aligned bounding box coordinates
            new_label_out = os.path.join(OUTPUT_LABELS, f"{filename}_aug.txt")
            with open(new_label_out, 'w') as f:
                for box, cls_id in zip(transformed['bboxes'], transformed['class_labels']):
                    # Reformat back to standard YOLO structure: [class x_c y_c w h]
                    f.write(f"{cls_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
            written += 1
        
        except Exception as e:
            # Count failures instead of hiding them, and show the first few reasons
            failed += 1
            if failed <= 5:
                print(f"Skipped {filename}: {e}")

print(f"Data Augmentation Complete. {written} written, {failed} failed. Output routed to datasets/VisDrone_Augmented/")