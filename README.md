# Pothole Detection with YOLO26

Real-time pothole detection on road video, comparing two YOLO26 models (small and nano) trained on the same dataset.

## Overview

This project trains and evaluates two object detection models, **YOLO26s** and **YOLO26n**, to detect potholes in road images and video. The goal was to find out whether the much smaller nano model can match the small model, since a lighter model is easier to deploy on low-power devices.

## Dataset

- Source: Roboflow Universe, project `pothole-ks92t` (version 1), exported in YOLO26 format
- Link: https://universe.roboflow.com/zouzo-ljtwj/pothole-ks92t
- Class: `pothole`
- The test split has 47 images containing 97 pothole instances

## Training

Both models were fine-tuned from pretrained YOLO26 weights for 50 epochs at 640x640 with batch size 8 (see `train.ipynb`).

## Results

Both models were evaluated on the held-out test split, on a Tesla T4 GPU in Google Colab and on a laptop CPU (Intel Core i5-1035G4).

| | YOLO26s | YOLO26n |
|---|---|---|
| Parameters | 9.47M | 2.39M |
| Compute (GFLOPs) | 20.8 | 5.4 |
| Precision | 0.944 | 0.950 |
| Recall | 0.877 | 0.907 |
| mAP50 | 0.954 | 0.975 |
| mAP50-95 | 0.783 | 0.791 |
| Inference time, T4 GPU (Colab) | 14.6 ms | 14.5 ms |
| Inference time, laptop CPU | 170.5 ms | 62.2 ms |

**Conclusion:** YOLO26n matched YOLO26s on every accuracy metric while using about a quarter of the parameters and compute. On a GPU the two had the same inference time, but on a laptop CPU YOLO26n was roughly 2.7x faster (62 ms vs 170 ms per image), so it is the better fit for low-power deployment.

### Confusion matrix

![Confusion matrix](assets/confusion_matrix.png)

Confusion matrix on the test split.

### Limitations

- The test set is small (47 images), so the differences between the two models are within noise. The fair reading is that they perform about the same, not that one is better.
- Speed was measured once on a single GPU and a single laptop CPU, not on real edge hardware such as a Raspberry Pi or Jetson, so the CPU figures are approximate.

## Project structure

```
pothole-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── pothole_detection.py     # run detection on a video
├── evaluate.py              # compute test-set metrics
├── train.ipynb              # training notebook
├── weights/
│   ├── yolo26s_best.pt
│   └── yolo26n_best.pt
└── assets/
    └── confusion_matrix.png
```

## Installation

```
pip install -r requirements.txt
```

`requirements.txt` contains:

```
ultralytics
cvzone
```

## Usage

### Run detection on a video

1. Put a road video in the project folder and set `VIDEO_PATH` in `pothole_detection.py` (the sample video is not included in this repo). To use a webcam instead, set `VIDEO_PATH = 0`.
2. Set `MODEL` at the top of the script to `"s"` (YOLO26s) or `"n"` (YOLO26n).
3. Run:

```
python pothole_detection.py
```

Press `q` to quit.

### Evaluate the models

Download the dataset from Roboflow (it includes a `data.yaml`), set `DATA_YAML` at the top of `evaluate.py`, and run `python evaluate.py`. Or run the same code directly:

```python
from ultralytics import YOLO

data_yaml = "path/to/dataset/data.yaml"

for name, path in {"YOLO26s": "weights/yolo26s_best.pt",
                   "YOLO26n": "weights/yolo26n_best.pt"}.items():
    r = YOLO(path).val(data=data_yaml, split="test", verbose=False)
    print(name, "| mAP50:", round(r.box.map50, 3), "| mAP50-95:", round(r.box.map, 3),
          "| precision:", round(r.box.mp, 3), "| recall:", round(r.box.mr, 3),
          "| inference ms/img:", round(r.speed["inference"], 1))
```

## Tools

Python, Ultralytics YOLO26, OpenCV, cvzone, Roboflow, Google Colab
