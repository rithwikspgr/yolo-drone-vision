import argparse
import os
from multiprocessing import Pool

import albumentations as A
import cv2

# ==========================================
# 1. SOURCE DATA AND OUTPUT
# ==========================================
# Every recipe starts from the clean VisDrone training set and its ground-truth labels
INPUT_IMAGES = "datasets/VisDrone/images/train"
INPUT_LABELS = "datasets/VisDrone/labels/train"

# Each recipe writes to datasets/<Name>/images and datasets/<Name>/labels,
# with the recipe name added to every file name (e.g. 0000002_00005_d_0000014_ratri.jpg)
OUTPUT_ROOT = "datasets"


# ==========================================
# 2. VERSION-SAFE HELPERS
# ==========================================
# Albumentations 2.0 renamed some arguments. These helpers try the new name first
# and fall back to the old one, so the script runs on either version.
def fog(coef_low, coef_high, p):
    try:
        return A.RandomFog(fog_coef_range=(coef_low, coef_high), p=p)
    except TypeError:
        return A.RandomFog(fog_coef_lower=coef_low, fog_coef_upper=coef_high, p=p)


def gauss_noise(var_low, var_high, p):
    """Gaussian noise given as pixel variance on the 0-255 scale."""
    try:
        return A.GaussNoise(std_range=(var_low ** 0.5 / 255, var_high ** 0.5 / 255), p=p)
    except TypeError:
        return A.GaussNoise(var_limit=(var_low, var_high), p=p)


# ==========================================
# 3. THE RECIPES
# ==========================================
def vayu():
    """Vayu (wind and weather): rain, fog and motion blur. Same recipe as mass_augment.py."""
    return [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.MotionBlur(blur_limit=7, p=0.4),
        A.RandomRain(drop_length=20, p=0.2),
        fog(0.3, 0.5, p=0.2),
    ]


def ratri():
    """Ratri (night): dark, low-contrast, washed-out colour, high-ISO sensor noise."""
    return [
        A.HorizontalFlip(p=0.5),
        A.RandomGamma(gamma_limit=(150, 220), p=1.0),  # gamma > 100 darkens: mid-grey drops to about a quarter
        A.RandomBrightnessContrast(brightness_limit=(-0.12, -0.04), contrast_limit=(-0.3, -0.1), p=1.0),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=(-50, -20), val_shift_limit=0, p=0.8),
        A.ISONoise(color_shift=(0.02, 0.06), intensity=(0.2, 0.5), p=0.8),
        gauss_noise(10, 60, p=0.5),
        A.MotionBlur(blur_limit=5, p=0.3),
        A.ToGray(p=0.15),
    ]


def surya():
    """Surya (sun): glare, sun flare, over-exposure, hard shadows and heat haze."""
    return [
        A.HorizontalFlip(p=0.5),
        A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=300, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=(0.15, 0.35), contrast_limit=(-0.35, -0.1), p=0.8),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=(-30, -10), val_shift_limit=(0, 15), p=0.5),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), p=0.4),
        fog(0.05, 0.15, p=0.25),
    ]


RECIPES = {"vayu": vayu, "ratri": ratri, "surya": surya}


# ==========================================
# 4. PER-IMAGE WORK
# ==========================================
def load_boxes(label_path):
    """Read a YOLO label file, clipping each box to the image so Albumentations accepts it."""
    boxes, classes = [], []
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            x_c, y_c, w, h = map(float, parts[1:])
            # Some VisDrone labels sit a hair outside [0, 1] after rounding; clip them back in
            eps = 1e-6
            x1, y1 = max(eps, x_c - w / 2), max(eps, y_c - h / 2)
            x2, y2 = min(1 - eps, x_c + w / 2), min(1 - eps, y_c + h / 2)
            if x2 <= x1 or y2 <= y1:
                continue  # nothing left of this box after clipping
            boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
            classes.append(int(parts[0]))
    return boxes, classes


def init_worker(recipe):
    # Each worker process builds its own copy of the transform
    global transform
    cv2.setNumThreads(1)  # the pool already runs one process per core
    transform = A.Compose(RECIPES[recipe](), bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))


def process(job):
    name, out_image, out_label = job
    if os.path.exists(out_image) and os.path.exists(out_label):
        return "skipped"  # already made on an earlier run
    label_path = os.path.join(INPUT_LABELS, name + ".txt")
    if not os.path.exists(label_path):
        return "no label"
    image = cv2.imread(os.path.join(INPUT_IMAGES, name + ".jpg"))
    if image is None:
        return "unreadable"
    boxes, classes = load_boxes(label_path)
    if not boxes:
        return "no boxes"
    try:
        out = transform(image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), bboxes=boxes, class_labels=classes)
    except Exception as e:
        return f"failed: {name}: {e}"
    cv2.imwrite(out_image, cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR))
    with open(out_label, "w") as f:
        for box, cls_id in zip(out["bboxes"], out["class_labels"]):
            f.write(f"{int(cls_id)} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
    return "written"


# ==========================================
# 5. RUN
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Force-multiply the VisDrone training set with one recipe.")
    parser.add_argument("recipe", choices=sorted(RECIPES), help="which dataset to build")
    parser.add_argument("--limit", type=int, default=None, help="only do the first N images, for a trial run")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of parallel processes")
    args = parser.parse_args()

    out_dir = os.path.join(OUTPUT_ROOT, args.recipe.capitalize())
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)

    names = sorted(f[:-4] for f in os.listdir(INPUT_IMAGES) if f.endswith(".jpg"))[: args.limit]
    jobs = [
        (n,
         os.path.join(out_dir, "images", f"{n}_{args.recipe}.jpg"),
         os.path.join(out_dir, "labels", f"{n}_{args.recipe}.txt"))
        for n in names
    ]
    print(f"Building {out_dir} from {len(jobs)} images with {args.workers} workers...")

    counts = {}
    with Pool(args.workers, initializer=init_worker, initargs=(args.recipe,)) as pool:
        for i, result in enumerate(pool.imap_unordered(process, jobs, chunksize=8), 1):
            key = "failed" if result.startswith("failed") else result
            counts[key] = counts.get(key, 0) + 1
            if key == "failed" and counts[key] <= 5:
                print(result)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} done")

    print(f"Finished {out_dir}: {counts}")
