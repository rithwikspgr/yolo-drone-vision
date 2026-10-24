# this is an example of eliminating overlapping bounding boxes.

def calculate_iou(box1, box2):
    x_inter1 = max(box1[0], box2[0])
    y_inter1 = max(box1[1], box2[1])
    x_inter2 = min(box1[2], box2[2])
    y_inter2 = min(box1[3], box2[3])

    inter_width = max(0, x_inter2 - x_inter1)
    inter_height = max(0, y_inter2 - y_inter1)
    intersection_area = inter_width * inter_height

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - intersection_area
    return 0 if union_area == 0 else intersection_area / union_area

def nms(detections, iou_threshold=0.5):
    # Sort detections by confidence (index 4) in descending order
    detections = sorted(detections, key=lambda x: x[4], reverse=True)
    
    kept_boxes = []
    
    while len(detections) > 0:
        # Pop the highest confidence box remaining in the list
        current_box = detections.pop(0)
        kept_boxes.append(current_box)
        
        remaining_boxes = []
        for box in detections:
            # Measure overlap with all remaining boxes
            iou = calculate_iou(current_box, box)
            
            # Keep the box only if the overlap is below our threshold
            if iou < iou_threshold:
                remaining_boxes.append(box)
                
        # Overwrite the detections queue, effectively deleting the duplicates
        detections = remaining_boxes
        
    return kept_boxes

# The raw detection cluster
raw_detections = [
    [100, 100, 210, 210, 0.95], # Box 1: Target A
    [500, 500, 550, 550, 0.90], # Box 4: Target B
    [95, 105, 205, 215, 0.89],  # Box 2: Duplicate of Target A
    [105, 95, 215, 205, 0.75]   # Box 3: Duplicate of Target A
]

# Run the algorithm
filtered_targets = nms(raw_detections, iou_threshold=0.5)

print("Final Locked Targets:")
for target in filtered_targets:
    print(target)