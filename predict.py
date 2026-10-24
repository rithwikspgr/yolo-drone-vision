from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt") 

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg", 
    device="mps"
)

# Extract the annotated image as a raw numpy array
annotated_frame = results[0].plot()

# Prints a combined tensor where each row is: [x1, y1, x2, y2, confidence, class_id]
print(results[0].boxes.data)

# Render using OpenCV instead of Apple Preview
cv2.imshow("Targeting Feed", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()

"""def calculate_iou(box1, box2):
    # Each box is [x1, y1, x2, y2]
    # Calculate intersection coordinates
    x_inter1 = max(box1[0], box2[0])
    y_inter1 = max(box1[1], box2[1])
    x_inter2 = min(box1[2], box2[2])
    y_inter2 = min(box1[3], box2[3])

    # Calculate intersection area (use max to handle non-overlapping boxes)
    inter_width = max(0, x_inter2 - x_inter1)
    inter_height = max(0, y_inter2 - y_inter1)
    intersection_area = inter_width * inter_height

    # Calculate areas of individual boxes
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Calculate union area
    union_area = box1_area + box2_area - intersection_area

    # Prevent division by zero
    if union_area == 0:
        return 0

    return intersection_area / union_area

# Test the function
b1 = [379, 229, 796, 728]
b2 = [380, 230, 790, 720]
print(f"IoU Score: {calculate_iou(b1, b2):.4f}")"""