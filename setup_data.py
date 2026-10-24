from ultralytics import YOLO
model = YOLO("yolo11n.pt")

# Passing 'VisDrone.yaml' automatically triggers the download sequence 
# before attempting to execute transfer learning on the GPU.
model.train(data="VisDrone.yaml", epochs=1, imgsz=640, device="mps")

"""path: ../datasets/VisDrone
train: VisDrone2019-DET-train/images
val: VisDrone2019-DET-val/images

# Number of classes (nc) and their corresponding string names
nc: 10
names: ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']"""

