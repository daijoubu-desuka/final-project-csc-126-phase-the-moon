# Phase Your Moon: YOLOv8 Training, Evaluation, and Prediction

**Author:** Anthony Adlawon  
**Course:** CSC 126 Graphics and Visual Computing - Final Project

This standalone Python example shows how to train a YOLOv8 model, evaluate it on a
dataset split, and run predictions on images, folders, or videos.

## Before you run it

1. Prepare the resolved dataset configuration:

   ```powershell
   .\venv\Scripts\python.exe pym.py prepare
   ```

2. Save the Python code below as `moon_yolov8.py` in the project root.
3. Ensure your virtual environment has the dependencies from `requirements.txt`.

## Commands

Train for 30 epochs:

```powershell
.\venv\Scripts\python.exe moon_yolov8.py train --model yolov8n.pt --epochs 30
```

Evaluate the test split:

```powershell
.\venv\Scripts\python.exe moon_yolov8.py val --weights models\best.pt --split test
```

Predict on your own test photos:

```powershell
.\venv\Scripts\python.exe moon_yolov8.py predict --weights models\best.pt --source my_test_photos
```

Predict on a video:

```powershell
.\venv\Scripts\python.exe moon_yolov8.py predict --weights models\best.pt --source my_test_photos\moon_clip.mp4
```

> **Weights note:** training saves `best.pt` inside the run's `weights` folder under
> `runs\phase_your_moon`. Copy that file to `models\best.pt` before using the validation
> and prediction commands above, or pass its actual path with `--weights`.

## Python script

```python
"""Phase Your Moon - YOLOv8 training, evaluation and inference.
Author: Anthony Adlawon | CSC 126 Final Project

Usage:
    python moon_yolov8.py train   --model yolov8n.pt --epochs 30
    python moon_yolov8.py val     --weights models/best.pt
    python moon_yolov8.py predict --weights models/best.pt --source my_test_photos
    python moon_yolov8.py predict --weights models/best.pt --source my_test_photos/moon_clip.mp4
"""
import argparse

from ultralytics import YOLO

DATA = "dataset/data_resolved.yaml"   # written by `python pym.py prepare`
VARIANTS = ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt")

# Mild augmentation. Horizontal flip is OFF: mirroring a waxing moon makes it
# look waning and would corrupt the labels.
AUG = dict(hsv_h=0.015, hsv_s=0.4, hsv_v=0.4, degrees=10.0, translate=0.1,
           scale=0.3, fliplr=0.0, flipud=0.0, mosaic=1.0)


def train(model_name, epochs, imgsz, batch, device):
    """Fine-tune a COCO-pretrained YOLOv8 variant on the moon-phase dataset."""
    if model_name not in VARIANTS:
        raise SystemExit(f"--model must be one of {VARIANTS}")
    if not 20 <= epochs <= 50:
        raise SystemExit("Course requirement: 20-50 epochs")
    model = YOLO(model_name)
    model.train(data=DATA, epochs=epochs, imgsz=imgsz, batch=batch,
                device=device, project="runs/phase_your_moon", name="moon_detection",
                seed=0, plots=True, **AUG)
    # best.pt is saved in the run's weights/ folder


def validate(weights, split):
    """Precision, recall, mAP50, mAP50-95 and inference speed on val or test."""
    model = YOLO(weights)
    m = model.val(data=DATA, split=split, imgsz=640)
    print(f"[{split}] P={m.box.mp:.3f}  R={m.box.mr:.3f}  "
          f"mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}  "
          f"inference={m.speed['inference']:.1f} ms/img")


def predict(weights, source, conf):
    """Run the trained weights on new images, a folder, or a video."""
    model = YOLO(weights)
    results = model.predict(source=source, conf=conf, save=True,
                            project="outputs", name="my_predictions")
    for r in results:
        if len(r.boxes) == 0:
            print(f"{r.path}: no detection")
        for box in r.boxes:
            print(f"{r.path}: {model.names[int(box.cls)]}  conf={float(box.conf):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "val", "predict"])
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--source", default="my_test_photos")
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    if a.mode == "train":
        train(a.model, a.epochs, a.imgsz, a.batch, a.device)
    elif a.mode == "val":
        validate(a.weights, a.split)
    else:
        predict(a.weights, a.source, a.conf)
```
