```
 ____  _   _    _    ____  _____   __   _____  _   _ ____    __  __  ___   ___  _   _
|  _ \| | | |  / \  / ___|| ____|  \ \ / / _ \| | | |  _ \  |  \/  |/ _ \ / _ \| \ | |
| |_) | |_| | / _ \ \___ \|  _|     \ V / | | | | | | |_) | | |\/| | | | | | | |  \| |
|  __/|  _  |/ _ \ ___) | |___     | || |_| | |_| |  _ <  | |  | | |_| | |_| | |\  |
|_|   |_| |_/_/ \_\____/|_____|    |_| \___/ \___/|_| \_\ |_|  |_|\___/ \___/|_| \_|
```

```console
$ whoami
Anthony Adlawon

$ cat project.info
project : Phase Your Moon - moon phase detection with YOLOv8 + OpenCV
course  : CSC 126 Graphics and Visual Computing - Final Project, 1st Sem 2026-2027
option  : 1 (continue midterm project, with new documented improvements)
school  : Caraga State University - College of Computing and Information Sciences
author  : Anthony Adlawon
course and section: CSC 126 FNHX1
link for zip file: https://drive.google.com/file/d/1QMm7rL_ykMRUfqQI7-wFkNK0QY81lM-b/view?usp=sharing
```

---

## `$ pym --help`

Everything runs through one command line entry point, `pym.py`:

```console
$ python pym.py
  audit    scan dataset for duplicate photos / split leakage
  clean    rebuild leak-free split (add --apply to activate it)
  prepare  inspect dataset, class balance, write data_resolved.yaml
  train    fine-tune YOLOv8   e.g. train --model yolov8s.pt --epochs 30
  eval     P / R / mAP50 / ms-per-image + curves + confusion matrix
  predict  predict DIR  -> annotated images + predictions.csv
  video    video FILE   -> annotated video in outputs/videos/
  report   generate REPORT.md from real artifacts
  app      open the Tkinter dashboard
```

## `$ ./setup.sh`

```console
$ python -m venv venv
$ venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
$ pip install -r requirements.txt  # Linux only: sudo apt install python3-tk
```
Python 3.9-3.12. For an NVIDIA GPU install the CUDA build of PyTorch first (pytorch.org). Training on a CPU is slow (about 6 min/epoch on the midterm laptop), so use Google Colab (free GPU) for the 20-50 epoch run, then copy `best.pt` into `models/`.

## `$ cat dataset.license`

| Field | Value |
|---|---|
| Name | `phase-your-moon-fzbbg`, version 1 (from `dataset/data.yaml`) |
| Current Roboflow fork | https://app.roboflow.com/anthonys-workspace-ukbfd/phase-your-moon-fzbbg/1 |
| Original source | https://universe.roboflow.com/smcm-ai-class/phase-your-moon |
| Project author | Anthony Adlawon (forked/exported version) |
| License | CC BY 4.0 (as recorded in `dataset/data.yaml`; credit required) |
| Format | YOLOv8, 8 classes, bounding boxes |
| Preprocessing | No preprocessing or augmentation in the current export; training augmentation is configured in `src/train.py` |

Download (either way `data.yaml` must end up at `dataset/data.yaml`):
```console
$ # Roboflow project -> Versions -> version 1 -> Download Dataset -> YOLOv8
$ # Or: Roboflow(api_key="YOUR_KEY").workspace("anthonys-workspace-ukbfd").project("phase-your-moon-fzbbg").version(1).download("yolov8", location="dataset")
```
Never commit your API key.

Classes (IDs are read from `data.yaml`, never reordered; original spelling kept):
`0 First Quarter Moon | 1 Full Moon | 2 New Moon | 3 Third Quarter Moon | 4 Waning Gibbous Moon | 5 Wanning Cresent Moon | 6 Waxing Cresent Moon | 7 Waxing Gibbous Moon`

---

## `$ git diff midterm..final` - what is new in the final project

The rubric requires the final to *clearly demonstrate additional work*. These are the improvements over the midterm:

| # | Improvement | Where |
|---|---|---|
| 1 | **Previous export audit found train/valid/test leakage.** That 1,430-image dataset is no longer included; those findings do not describe the active fork. Audit the active fork before claiming its splits are leak-free. | `python pym.py audit` |
| 2 | **Leak-free dataset workflow.** Exact decoded-pixel duplicates can be assigned to one split using a seeded, approximate class-stratified split. Run `prepare` afterward and record the actual counts. | `python pym.py clean` |
| 3 | **Training guard.** `src/train.py` now rejects epochs outside 20-50 and non-YOLOv8 variants, and saves `train_config.json` with the exact settings. The midterm run in `runs/` was **1 epoch** (see its `args.yaml`), which is not valid for this rubric. | `src/train.py` |
| 4 | **Report generated from real artifacts.** `REPORT.md` uses the active dataset configuration and checks training weights plus the `data.yaml` fingerprint; missing or stale results are flagged instead of presented as final. | `python pym.py report` |
| 5 | **Terminal-first workflow** (`pym.py`) and a per-frame video log in the terminal. | `pym.py`, `src/video_detection.py` |
| 6 | **`my_test_photos/`** folder for your own unseen test images. | `my_test_photos/` |

The active cleaned fork has 418 train / 119 validation / 63 test images. Its audit found 7
exact-duplicate groups and 0 groups crossing splits. `python pym.py prepare` checks the labels
and records class balance. Exact-pixel checks do not detect every near-duplicate.
The unclean copy of the active fork is preserved in `dataset_original/fork_before_clean/`.
Because `dataset_original/` exists, `clean --apply` will refuse to overwrite a backup; review
`dataset_clean/` before replacing any active data.

---

## `$ python pym.py prepare` - Preprocessing and augmentation (Instruction 3)

Reads `data.yaml`, resolves train/valid/test paths, writes `dataset/data_resolved.yaml`, reports missing labels, corrupted images, invalid boxes and polygon labels, and saves sample images and a class chart to `outputs/dataset_inspection/`.

Augmentation applied (Ultralytics online augmentation, `AUGMENTATION` in `src/train.py`):

| Setting | Value | Why |
|---|---|---|
| `degrees` | 10 | small rotations |
| `translate` | 0.1 | limited shift |
| `scale` | 0.3 | scale variation |
| `hsv_h / hsv_s / hsv_v` | 0.015 / 0.4 / 0.4 | colour cast, saturation, exposure |
| `mosaic` | 1.0 | 4 images per sample (default) |
| `fliplr / flipud` | **0 / 0** | mirroring turns waxing into waning and would corrupt the labels |

## `$ python pym.py train` - Model selection and training (Instruction 5)

```console
$ python pym.py train                                  # yolov8n, 30 epochs, imgsz 640
$ python pym.py train --model yolov8s.pt --epochs 40 --batch 16
```
**Why YOLOv8n:** it is a practical COCO-pretrained baseline with lower compute requirements than m/l/x. Justify the final choice with your own measured results; do not claim a speed or accuracy benefit without measuring it.

Outputs: `runs/phase_your_moon/moon_detection/` (weights, `results.csv`, plots, `train_config.json`). `best.pt` is copied to `models/best.pt`.

## `$ python pym.py eval` - Metrics (Instruction 6)

```console
$ python pym.py eval
```
Writes to `outputs/evaluation/`: `metrics_val.json`, `metrics_test.json`, `per_class_*.csv`, `evaluation_summary.md`, `training_curves.png`, confusion matrices, per-class mAP50 charts.

- **Precision** - of the boxes predicted, the share that are right.
- **Recall** - of the real moons, the share found.
- **mAP50** - average precision at IoU 0.5, averaged over classes.
- **Inference speed** - ms/image from Ultralytics' `speed` dictionary (preprocess / inference / postprocess).

Final numbers go in `REPORT.md` via `python pym.py report`. **Do not copy numbers from the old 1-epoch run.**

## `$ python pym.py predict my_test_photos` - Unseen-image testing (Instruction 7)

```console
$ python pym.py predict my_test_photos      # images -> outputs/images/batch_<time>/ + predictions.csv
$ python pym.py video my_test_photos/clip.mp4
$ python pym.py app                         # GUI: image / video / webcam
```
Open `predictions.csv`, fill `expected_label` and `correct`, and report: correct detections, wrong phases, missed moons, confidence scores, limitations. Test files must be **your own** photos/videos, never dataset images.

> **Heads-up:** the 13 files currently in `Moons_Detected/` look like images saved from the web (names like `images (8).jpg`). The rubric asks for images or videos **captured by you**. Photograph the real moon (or a moon on a screen/print you photographed yourself) and put those in `my_test_photos/`.

---

## `$ cat rubric_checklist.txt`

| Rubric item (pts) | Command / proof | Done |
|---|---|---|
| Dataset version creation (20) | `audit` + `clean` + augmentation table above; explain why flips are off | [ ] |
| Dataset download and structure (20) | show `dataset/` folders, `data.yaml`, class names, labels, split, sample images from `prepare` | [ ] |
| Model training, metrics, graphs (30) | `train` 20-50 epochs, then `eval`; show P, R, mAP50, speed, curves, confusion matrix, interpretation | [ ] |
| Testing on new data (30) | `predict` / `video` on **your** photos; discuss confidence, errors, misses, limits | [ ] |
| Deliverables | `REPORT.md` (documentation), YouTube link (<= 20 min, Public/Unlisted), this code | [ ] |
| Deadline | link in the class Google Sheet by **December 20, 2026, 11:59 PM** | [ ] |

A 20-minute shot list is in `VIDEO_SCRIPT.md`.

## `$ cat limitations.log`

```
[WARN] limited independent moon images can still weaken generalisation; inspect the cleaned split sizes
[WARN] similar phases get confused (Gibbous vs Full, Quarter vs Crescent)
[WARN] class meaning depends on moon orientation/hemisphere (hence no flips)
[WARN] clouds, glare, tiny moon, over/under-exposure may cause misses
[WARN] app returns at most one detection per image (dataset has one moon per image)
[INFO] webcam mode is a testing feature; a webcam cannot reliably photograph the moon
[INFO] class name "Wanning Cresent Moon" keeps the dataset's original spelling
```

## `$ cat CREDITS`
Author: **Anthony Adlawon**. Active dataset fork: `phase-your-moon-fzbbg`, Roboflow, CC BY 4.0. Original source: `smcm-ai-class/phase-your-moon` (credit retained under CC BY 4.0). Framework: Ultralytics YOLOv8 (AGPL-3.0). Libraries: OpenCV, Pillow, Matplotlib, pandas, PyYAML, Tkinter.
#
