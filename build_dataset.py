import os
import shutil
from roboflow import Roboflow

# ==========================================
# 1. DOWNLOAD THE RAW DATASETS
# ==========================================
# The API key comes from an environment variable, so it never sits in this file.
# Set it in the terminal before running:  export ROBOFLOW_API_KEY="your-key"
api_key = os.environ.get("ROBOFLOW_API_KEY")
if not api_key:
    raise SystemExit('ROBOFLOW_API_KEY is not set. Run: export ROBOFLOW_API_KEY="your-key"')
rf = Roboflow(api_key=api_key)

# Each download is pinned to version 1, the version these notes describe
print("Fetching Ball Dataset...")
ball_ds = rf.workspace("soccernet").project("soccernet-ball").version(1).download("yolov8")

print("Fetching Carton Dataset...")
carton_ds = rf.workspace("yolo-v5").project("carton-zey6x").version(1).download("yolov8")

print("Fetching Plastic Bottle Dataset...")
bottle_ds = rf.workspace("yolo-nznfs").project("plastic-bottles-ip5yb-uziag").version(1).download("yolov8")

# ==========================================
# 2. DEFINE SOURCES, CLASS MAPS & OUTPUT
# ==========================================
# id_map: source class ID -> merged class ID. Boxes with an ID not in the map get dropped.
# carton-1 has three classes (0 carton, 1 paper, 2 tetra); all three are drink cartons,
# so all three map to merged class 1.
datasets = {
    "ball": {"location": ball_ds.location, "id_map": {"0": "0"}},
    "carton": {"location": carton_ds.location, "id_map": {"0": "1", "1": "1", "2": "1"}},
    "plastic_bottle": {"location": bottle_ds.location, "id_map": {"0": "2"}},
}

OUTPUT_ROOT = "Custom_Merged_Dataset"
VAL_FRACTION = 0.2  # share held out for validation when a dataset has no valid/ or test/ split
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".JPG"]

# Start from an empty output folder so files from an older build can't linger
if os.path.exists(OUTPUT_ROOT):
    shutil.rmtree(OUTPUT_ROOT)
for split in ["train", "valid"]:
    os.makedirs(f"{OUTPUT_ROOT}/{split}/images")
    os.makedirs(f"{OUTPUT_ROOT}/{split}/labels")

# ==========================================
# 3. RE-INDEX AND COPY, ONE IMAGE AT A TIME
# ==========================================
def copy_pair(class_name, split_dir, base_name, id_map, out_split):
    """Re-index one label file and copy it, with its image, into the merged dataset.
    Returns the number of boxes written, or None if the image is missing."""
    for ext in IMAGE_EXTS:
        src_image = os.path.join(split_dir, "images", base_name + ext)
        if os.path.exists(src_image):
            break
    else:
        return None  # a label with no image: skip it

    new_lines = []
    with open(os.path.join(split_dir, "labels", base_name + ".txt")) as f_in:
        for line in f_in:
            parts = line.strip().split()
            if len(parts) == 5 and parts[0] in id_map:
                parts[0] = id_map[parts[0]]
                new_lines.append(" ".join(parts))

    # Prefix the class name so two datasets can't overwrite each other's files
    new_name = f"{class_name}_{base_name}"
    with open(os.path.join(OUTPUT_ROOT, out_split, "labels", new_name + ".txt"), "w") as f_out:
        f_out.writelines(l + "\n" for l in new_lines)
    shutil.copy(src_image, os.path.join(OUTPUT_ROOT, out_split, "images", new_name + ext))
    return len(new_lines)

print("Starting Dataset Merge and Re-indexing...")
summary = []

for class_name, info in datasets.items():
    # Map each source split to a merged split: valid/ and test/ both become validation data
    split_plan = {"train": "train", "valid": "valid", "test": "valid"}
    has_val = any(os.path.isdir(os.path.join(info["location"], s)) for s in ["valid", "test"])

    for src_split, out_split in split_plan.items():
        split_dir = os.path.join(info["location"], src_split)
        labels_dir = os.path.join(split_dir, "labels")
        if not os.path.isdir(labels_dir):
            continue

        # Sorted, so the split is the same every run
        base_names = sorted(f[:-4] for f in os.listdir(labels_dir) if f.endswith(".txt"))

        # No validation split in this dataset: hold out the LAST 20% of the training images.
        # SoccerNet images are consecutive video frames, so a random pick would put
        # near-identical neighbouring frames in both train and valid.
        n_val = int(len(base_names) * VAL_FRACTION) if (src_split == "train" and not has_val) else 0
        cut = len(base_names) - n_val

        for i, base_name in enumerate(base_names):
            target = "valid" if i >= cut else out_split
            boxes = copy_pair(class_name, split_dir, base_name, info["id_map"], target)
            if boxes is not None:
                summary.append((class_name, target, boxes))

# ===============================================
# 4. REPORT AND WRITE THE YOLO CONFIGURATION YAML
# ===============================================
for class_name in datasets:
    for split in ["train", "valid"]:
        rows = [b for c, s, b in summary if c == class_name and s == split]
        empty = sum(1 for b in rows if b == 0)
        print(f"{class_name:15s} {split:5s}: {len(rows):5d} images, {sum(rows):5d} boxes, {empty:4d} empty labels")

yaml_content = """path: Custom_Merged_Dataset
train: train/images
val: valid/images  # held-out images the model never trains on

nc: 3
names: ['ball', 'carton', 'plastic_bottle']
"""

with open("Custom_3_Class.yaml", "w") as yaml_file:
    yaml_file.write(yaml_content)

print("SUCCESS: 3-Class Custom Dataset built! You can now start training with Custom_3_Class.yaml")
