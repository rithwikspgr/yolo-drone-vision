# yolo-drone-vision

My work learning object detection with YOLO11 (Ultralytics) for aerial and drone use: from running a pretrained model, through custom NMS and transfer learning on the VisDrone dataset, to weather augmentation, video tracking and ONNX export for edge hardware. Everything ran locally on an Apple Silicon Mac (`device="mps"`).

## Scripts, in the order I wrote them

| Stage | File | What it does |
|---|---|---|
| Basics | `predict.py` | Runs pretrained YOLO11n on a sample image and prints the detection tensor |
| NMS | `IoU.py` | IoU and class-agnostic NMS on hand-made boxes |
| NMS | `customNMSfiltering.py` | Turns off YOLO's built-in NMS and filters raw boxes with my own class-aware NMS |
| Transfer learning | `setup_data.py` | Downloads VisDrone and trains YOLO11n for 1 epoch |
| Transfer learning | `test_custom.py` | Runs the 1-epoch model on a validation image |
| Telemetry | `flight_telemetry.py` | Prints the yaw/pitch pixel offset from the frame centre to the top detection |
| 50-epoch model | `train_production.py` | 50-epoch VisDrone training run |
| 50-epoch model | `flight_telemetry_2.py` | Telemetry with the 50-epoch model |
| Augmentation | `augment_data.py` | Single-image Albumentations demo (flip, noise, blur, brightness) |
| Augmentation | `100_augment.py`, `mass_augment.py` | Builds **Vayu**, a weather-augmented copy of the VisDrone training set (rain, fog, blur) |
| Augmentation | `force_multiply.py` | Builds any of my three augmented sets: **Vayu** (weather), **Ratri** (night) and **Surya** (sun glare) |
| Augmentation | `test_run.py` | Runs the clean-data model on augmented images |
| Weather training | `VisDrone_Weather.yaml`, `train_weather.py` | Trains on clean + augmented images together |
| Tracking | `drone_test.py`, `custom_bytetrack.yaml` | Tracks objects through video with BoT-SORT and saves an annotated HUD video |
| Edge export | `export_edge.py` | Exports the weather-trained model to ONNX |
| 3-class detector | `build_dataset.py`, `Custom_3_Class.yaml` | Downloads ball, carton and plastic-bottle datasets from Roboflow and merges them into one 3-class dataset |
| 3-class detector | `custom_train_3class.py`, `3class_onnx.py` | Trains the 3-class model and exports it to ONNX |

## Results

All VisDrone scores are on the clean VisDrone validation set.

| Run | Training data | Epochs | Best mAP50 | Folder |
|---|---|---|---|---|
| 1-epoch baseline | VisDrone | 1 | 0.108 | `runs/detect/train` |
| 50-epoch model | VisDrone | 50 | 0.287 | `runs/detect/aerospace_tracking/visdrone_50_epochs_v4` |
| Weather-trained model | VisDrone + Vayu (5,434 images) | 50 | 0.300 | `runs/detect/aerospace_tracking/visdrone_weather_hardened` |
| 3-class model (first build) | Ball + carton + plastic bottle | 50 | 0.841* | `runs/detect/train-2` |

\* The first 3-class build validated on its own training images, so this score is inflated. `build_dataset.py` now builds a proper held-out validation split.

`visdrone_50_epochs`, `_v2` and `_v3` are early attempts I stopped because their `batch`/`workers` settings were too slow. Their weights aren't included.

Each run folder has `results.csv`, `args.yaml`, the training curves, confusion matrices, and sample train/validation batches. `weights/best.pt` (and `best.onnx` where exported) are the final models.

`hud_tracking_output*.mp4` are tracking runs on downloaded footage. One run (`hud_tracking_output4.mp4`, 125 MB) is left out because it's over GitHub's 100 MB file limit.

## My augmented datasets

I built three force-multiplied versions of the VisDrone training set, each named for the condition it simulates:

| Dataset | Meaning | Simulates | Images |
|---|---|---|---|
| **Vayu** (वायु) | wind | rain, fog, motion blur | 5,434 |
| **Ratri** (रात्रि) | night | darkness, faded colour, high-ISO sensor noise, monochrome cameras | 6,471 |
| **Surya** (सूर्य) | sun | glare, sun flare, over-exposure, hard shadows, heat haze | 6,471 |

All three are on the [datasets-v1 release](https://github.com/rithwikspgr/yolo-drone-vision/releases/tag/datasets-v1), about 9.7 GB in 9 zip files. Each zip is a standalone part, and every part of a set unzips into the same folder:

```bash
mkdir -p datasets && cd datasets
gh release download datasets-v1 -R rithwikspgr/yolo-drone-vision
for f in *_part*.zip; do unzip -q "$f"; done
```

That gives `datasets/Vayu`, `datasets/Ratri` and `datasets/Surya`, each with `images/` and `labels/` in YOLO format (same 10 classes as VisDrone). `python force_multiply.py <vayu|ratri|surya>` can also rebuild any of them from VisDrone.

These sets are derived from the VisDrone2019-DET training images and labels (Zhu et al., [Detection and Tracking Meet Drones Challenge](https://arxiv.org/abs/2001.06303), IEEE TPAMI 2021), so VisDrone's terms of use apply to them too. The original VisDrone data isn't re-uploaded here; get it from the [official source](https://github.com/VisDrone/VisDrone-Dataset).

## Running it

```bash
python -m venv ~/yolo-env && source ~/yolo-env/bin/activate
pip install ultralytics opencv-python albumentations roboflow
python predict.py
```

`setup_data.py` downloads VisDrone into `datasets/` on the first run. `build_dataset.py` needs a Roboflow API key:

```bash
export ROBOFLOW_API_KEY="your-key"
python build_dataset.py
```

## Data

Datasets aren't included in this repo.

- [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), downloaded through Ultralytics' `VisDrone.yaml`.
- [SoccerNet Ball](https://universe.roboflow.com/soccernet/soccernet-ball) (CC BY 4.0), [carton](https://universe.roboflow.com/yolo-v5/carton-zey6x) (Public Domain) and [Plastic Bottles](https://universe.roboflow.com/yolo-nznfs/plastic-bottles-ip5yb-uziag) (CC BY 4.0), from Roboflow Universe.
