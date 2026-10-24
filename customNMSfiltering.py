# this tests the hypothetical scenario where YOLO filters are disabled So you're gonna have to self filter the bounding boxes using the NMS technique.

import cv2
from ultralytics import YOLO

# 1. The Math Functions (Updated for class-matching)
def calculate_iou(box1, box2):
    x_inter1, y_inter1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x_inter2, y_inter2 = min(box1[2], box2[2]), min(box1[3], box2[3])

    inter_width = max(0, x_inter2 - x_inter1)
    inter_height = max(0, y_inter2 - y_inter1)
    intersection_area = inter_width * inter_height

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - intersection_area
    return 0 if union_area == 0 else intersection_area / union_area

def custom_nms(detections, iou_threshold=0.5):
    # Sort by confidence (index 4)
    detections = sorted(detections, key=lambda x: x[4], reverse=True)
    kept_boxes = []
    
    while len(detections) > 0:
        current_box = detections.pop(0)
        kept_boxes.append(current_box)
        
        remaining_boxes = []
        for box in detections:
            iou = calculate_iou(current_box, box)
            
            # Defense systems track multiple asset types. 
            # We only suppress if IoU is high AND they share the same class ID (index 5).
            if not (iou > iou_threshold and current_box[5] == box[5]):
                remaining_boxes.append(box)
                
        detections = remaining_boxes
        
    return kept_boxes

# 2. Extract Raw Data
model = YOLO("yolo11n.pt")

# Disable internal NMS (iou=1.0) and lower confidence floor (conf=0.1)
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg", 
    device="mps",
    conf=0.1,
    iou=1.0
)

# Convert the PyTorch tensor to a standard Python list
raw_tensor = results[0].boxes.data.tolist()
print(f"Raw overlapping boxes detected: {len(raw_tensor)}")

# 3. Apply Custom NMS
filtered_data = custom_nms(raw_tensor, iou_threshold=0.45)
print(f"Boxes remaining after Custom NMS: {len(filtered_data)}")

# 4. Render the Results with OpenCV
image = cv2.imread(results[0].path)

for box in filtered_data:
    # Extract coordinates and convert to integers for drawing
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    confidence = box[4]
    
    # Draw green bounding box and confidence score
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(image, f"{confidence:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.imshow("Custom NMS Filtered Output", image)
cv2.waitKey(0)
cv2.destroyAllWindows()