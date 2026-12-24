"""
Traffic Signal Car Color Detection & People Counter
=====================================================

Trains a custom YOLOv8 detector (car + person) on your YOLO-format dataset,
trains a custom CNN color classifier on your labeled car-color data, then
runs a combined pipeline that:

  - Detects cars and people in an image, video, or live camera feed
  - Classifies each detected car's color (CNN model or HSV fallback)
  - Draws a RED rectangle around BLUE cars, a BLUE rectangle around all
    other colored cars, and a GREEN rectangle around people
  - Counts and reports the number of cars and people
  - Computes a Traffic Signal Simulation state (signal phase, pedestrian
    crossing request, and priority blue-car alert)

A Gradio GUI (image upload/preview, sample scene generator, confidence slider,
and annotated output) is included so you don't need a separate front end.

Install dependencies first:
    pip install ultralytics gradio opencv-python-headless torch torchvision pandas pyyaml pillow matplotlib

Usage
-----
    python car_color_detection.py --train-detector          # train YOLO car/person detector
    python car_color_detection.py --train-color             # train car color classifier
    python car_color_detection.py --image path/to/photo.jpg # run pipeline on one image, save result
    python car_color_detection.py --video path/to/video.mp4 # run pipeline on a video file
    python car_color_detection.py --simulate                # run an end-to-end synthetic traffic simulation
    python car_color_detection.py --gui                     # launch the Gradio GUI
    python car_color_detection.py --train-detector --train-color --gui   # do it all in one go

Dataset layout expected
------------------------
Detection dataset (YOLO format, class 0 = car, class 1 = person):

    detection_dataset/
    ├── images/{train,val}/*.jpg
    └── labels/{train,val}/*.txt

Color dataset — either:

  A) CSV manifest (COLOR_LABEL_SOURCE = "csv"):
       color_dataset/
       ├── images/            (cropped car images)
       └── labels.csv         (columns: filename,color)

  B) Folder-per-class (COLOR_LABEL_SOURCE = "folder"):
       color_dataset/
       ├── blue/*.jpg
       ├── red/*.jpg
       ├── black/*.jpg
       └── ...
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import yaml
from PIL import Image

# =====================================================================
# Configuration -- edit these to match your dataset / preferences
# =====================================================================

# ----- Detection dataset (YOLO format: car + person) -----
DETECTION_DATA_ROOT = "detection_dataset"          # <-- change to your path
CLASS_NAMES = ["car", "person"]                    # class_id 0 -> car, 1 -> person

# ----- Color dataset -----
COLOR_LABEL_SOURCE = "folder"                      # "csv" or "folder"
COLOR_DATASET_ROOT = os.path.join("color_dataset", "train")       # <-- change to your path
COLOR_CSV_PATH = os.path.join(COLOR_DATASET_ROOT, "labels.csv")   # used if COLOR_LABEL_SOURCE == "csv"
COLOR_IMAGES_DIR = os.path.join(COLOR_DATASET_ROOT, "images")     # used if COLOR_LABEL_SOURCE == "csv"

# ----- Training hyperparameters -----
DETECTION_EPOCHS = 60
DETECTION_IMGSZ = 640
DETECTION_BATCH = 16
DETECTION_MODEL_BASE = "yolov8n.pt"   # nano = fastest; yolov8s.pt / yolov8m.pt for more accuracy

COLOR_EPOCHS = 20
COLOR_IMG_SIZE = 96
COLOR_BATCH = 32
COLOR_LR = 1e-3

# ----- Output paths -----
RUNS_DIR = "runs_detect"
DET_WEIGHTS_PATH = os.path.join(
    RUNS_DIR,
    "car_person_detector",
    "weights",
    "best.pt",
)
COLOR_MODEL_PATH = "car_color_classifier.pt"

# The color that gets a RED rectangle (all other predicted colors get BLUE)
TARGET_COLOR = "blue"

CAR_CLASS_ID = CLASS_NAMES.index("car")
PERSON_CLASS_ID = CLASS_NAMES.index("person")

# COCO class IDs for pretrained YOLOv8 fallback (car=2, bus=5, truck=7, person=0)
COCO_CAR_IDS = {2, 5, 7}
COCO_PERSON_ID = 0


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_color_transforms():
    from torchvision import transforms
    eval_tf = transforms.Compose([
        transforms.Resize((COLOR_IMG_SIZE, COLOR_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_tf = transforms.Compose([
        transforms.Resize((COLOR_IMG_SIZE, COLOR_IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


# =====================================================================
# 1. Detector training (YOLOv8, car + person)
# =====================================================================

def build_data_yaml():
    from ultralytics import YOLO  # noqa: F401  (import check only)

    data_yaml = {
        "path": os.path.abspath(DETECTION_DATA_ROOT),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    os.makedirs(DETECTION_DATA_ROOT, exist_ok=True)
    data_yaml_path = os.path.join(DETECTION_DATA_ROOT, "data.yaml")
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    print("Wrote", data_yaml_path)
    return data_yaml_path


def train_detector():
    from ultralytics import YOLO

    data_yaml_path = build_data_yaml()
    model = YOLO(DETECTION_MODEL_BASE)
    model.train(
        data=data_yaml_path,
        epochs=DETECTION_EPOCHS,
        imgsz=DETECTION_IMGSZ,
        batch=DETECTION_BATCH,
        project=RUNS_DIR,
        name="car_person_detector",
        exist_ok=True,
    )

    weights_path = DET_WEIGHTS_PATH
    trainer = getattr(model, "trainer", None)
    if trainer is not None and getattr(trainer, "best", None):
        candidate = str(trainer.best)
        if os.path.exists(candidate):
            weights_path = candidate

    print("Best detector weights saved at:", weights_path)

    trained = YOLO(weights_path)
    metrics = trained.val(data=data_yaml_path)
    print(metrics)


# =====================================================================
# 2. Color classifier training (MobileNetV2 transfer learning)
# =====================================================================

def build_color_datasets():
    import pandas as pd
    import torch
    from torch.utils.data import Dataset, random_split

    train_tf, eval_tf = get_color_transforms()

    class CsvColorDataset(Dataset):
        """Reads a CSV manifest: columns = filename,color"""

        def __init__(self, csv_path, images_dir, transform, class_to_idx=None):
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"Color CSV manifest not found: {csv_path}")
            self.df = pd.read_csv(csv_path)
            required_cols = {"filename", "color"}
            if not required_cols.issubset(self.df.columns):
                raise ValueError(f"CSV must contain columns {required_cols}, got {set(self.df.columns)}")
            self.df = self.df.dropna(subset=["filename", "color"]).reset_index(drop=True)
            self.df["color_norm"] = self.df["color"].astype(str).str.strip().str.lower()
            self.images_dir = images_dir
            self.transform = transform
            classes = sorted(self.df["color_norm"].unique().tolist())
            self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(classes)}
            self.classes = [c for c, _ in sorted(self.class_to_idx.items(), key=lambda kv: kv[1])]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = os.path.join(self.images_dir, str(row["filename"]))
            with Image.open(img_path) as raw:
                img = raw.convert("RGB")
            img = self.transform(img)
            label = self.class_to_idx[row["color_norm"]]
            return img, label

    if COLOR_LABEL_SOURCE == "csv":
        full_train = CsvColorDataset(COLOR_CSV_PATH, COLOR_IMAGES_DIR, train_tf)
        classes, class_to_idx = full_train.classes, full_train.class_to_idx
        full_eval = CsvColorDataset(COLOR_CSV_PATH, COLOR_IMAGES_DIR, eval_tf, class_to_idx)
    elif COLOR_LABEL_SOURCE == "folder":
        from torchvision.datasets import ImageFolder
        if not os.path.isdir(COLOR_DATASET_ROOT):
            raise FileNotFoundError(f"Color dataset folder not found: {COLOR_DATASET_ROOT}")
        full_train = ImageFolder(COLOR_DATASET_ROOT, transform=train_tf)
        classes, class_to_idx = full_train.classes, full_train.class_to_idx
        full_eval = ImageFolder(COLOR_DATASET_ROOT, transform=eval_tf)
        if full_eval.class_to_idx != class_to_idx:
            raise RuntimeError("Mismatch in class_to_idx between train and eval ImageFolder datasets.")
    else:
        raise ValueError("COLOR_LABEL_SOURCE must be 'csv' or 'folder'")

    n = len(full_train)
    if n < 2:
        raise ValueError(f"Color dataset needs at least 2 images to split train/val, found {n}.")

    n_val = max(1, min(n - 1, int(0.15 * n)))
    n_train = n - n_val
    gen_train = torch.Generator().manual_seed(42)
    train_subset, _ = random_split(full_train, [n_train, n_val], generator=gen_train)
    gen_eval = torch.Generator().manual_seed(42)
    _, val_subset = random_split(full_eval, [n_train, n_val], generator=gen_eval)
    return train_subset, val_subset, classes


def build_color_model(num_classes):
    import torch.nn as nn
    from torchvision import models

    device = get_device()
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False  # freeze backbone, fine-tune head only
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model.to(device)


def run_epoch(model, loader, criterion, optimizer, train):
    import torch

    device = get_device()
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def train_color_classifier():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    train_ds, val_ds, classes = build_color_datasets()
    print("Color classes found:", classes)

    num_workers = 0 if os.name == "nt" else 2
    train_loader = DataLoader(train_ds, batch_size=COLOR_BATCH, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=COLOR_BATCH, shuffle=False, num_workers=num_workers)

    model = build_color_model(len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=COLOR_LR)

    best_val_acc = -1.0
    for epoch in range(1, COLOR_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, train=False)
        print(
            f"Epoch {epoch:02d}/{COLOR_EPOCHS} | train_loss={train_loss:.3f} train_acc={train_acc:.3f} "
            f"| val_loss={val_loss:.3f} val_acc={val_acc:.3f}"
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            parent = os.path.dirname(COLOR_MODEL_PATH)
            if parent:
                os.makedirs(parent, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "classes": classes}, COLOR_MODEL_PATH)

    print("Best val accuracy:", best_val_acc)
    print("Saved color classifier to:", COLOR_MODEL_PATH)


# =====================================================================
# 3. Combined inference pipeline & Simulation Engine
# =====================================================================

_det_model = None
_det_model_kind = None
_color_model = None
_color_classes = None


def _resolve_custom_detector_path():
    candidates = [
        DET_WEIGHTS_PATH,
        os.path.join("runs", "detect", RUNS_DIR, "car_person_detector", "weights", "best.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def get_detector(detector_mode="auto"):
    """
    Returns (model, kind) where kind is 'custom' or 'pretrained'.
    If detector_mode == 'auto', prefers custom trained weights and falls back
    to pretrained YOLOv8n COCO weights if custom weights are not found.
    """
    global _det_model, _det_model_kind
    if _det_model is not None and (detector_mode == "auto" or _det_model_kind == detector_mode):
        return _det_model, _det_model_kind

    from ultralytics import YOLO

    custom_path = _resolve_custom_detector_path()
    if detector_mode == "custom":
        if not custom_path:
            raise FileNotFoundError(
                f"Detector weights not found at {DET_WEIGHTS_PATH}. Run with --train-detector first."
            )
        _det_model = YOLO(custom_path)
        _det_model_kind = "custom"
    elif detector_mode == "pretrained":
        _det_model = YOLO(DETECTION_MODEL_BASE)
        _det_model_kind = "pretrained"
    elif detector_mode == "auto":
        if custom_path:
            _det_model = YOLO(custom_path)
            _det_model_kind = "custom"
        else:
            _det_model = YOLO(DETECTION_MODEL_BASE)
            _det_model_kind = "pretrained"
    else:
        raise ValueError(f"Invalid detector_mode: {detector_mode}")

    return _det_model, _det_model_kind


def get_color_model():
    global _color_model, _color_classes
    if _color_model is None or _color_classes is None:
        import torch

        if not os.path.exists(COLOR_MODEL_PATH):
            raise FileNotFoundError(
                f"Color classifier not found at {COLOR_MODEL_PATH}. Run with --train-color first."
            )
        device = get_device()
        try:
            checkpoint = torch.load(COLOR_MODEL_PATH, map_location=device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(COLOR_MODEL_PATH, map_location=device)
        _color_classes = list(checkpoint["classes"])
        _color_model = build_color_model(len(_color_classes))
        _color_model.load_state_dict(checkpoint["model_state"])
        _color_model.eval()
    return _color_model, _color_classes


def classify_car_color_hsv(crop_bgr):
    """
    Lightweight OpenCV HSV color classifier fallback for simulation or
    when the CNN color model has not been trained yet.
    """
    h, w = crop_bgr.shape[:2]
    # Focus on center 60% of the bounding box to reduce background road/sky noise
    y1, y2 = max(0, int(h * 0.2)), min(h, int(h * 0.8))
    x1, x2 = max(0, int(w * 0.2)), min(w, int(w * 0.8))
    roi = crop_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        roi = crop_bgr

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Separate low-saturation (achromatic) pixels from chromatic pixels
    chromatic_mask = (sat >= 45) & (val >= 40)
    total_px = roi.shape[0] * roi.shape[1]
    if total_px == 0:
        return "unknown"

    chromatic_ratio = float(np.count_nonzero(chromatic_mask)) / total_px
    if chromatic_ratio < 0.20:
        mean_val = float(np.mean(val))
        if mean_val < 65:
            return "black"
        if mean_val > 185:
            return "white"
        return "silver"

    chrom_hues = hue[chromatic_mask]
    # OpenCV Hue range is [0, 179]
    color_scores = {
        "red": int(np.count_nonzero((chrom_hues <= 10) | (chrom_hues >= 165))),
        "yellow": int(np.count_nonzero((chrom_hues >= 18) & (chrom_hues <= 35))),
        "green": int(np.count_nonzero((chrom_hues >= 36) & (chrom_hues <= 85))),
        "blue": int(np.count_nonzero((chrom_hues >= 86) & (chrom_hues <= 135))),
    }
    best_color = max(color_scores, key=lambda k: color_scores[k])
    return best_color if color_scores[best_color] > 0 else "gray"


def classify_car_color(crop_bgr, color_mode="auto"):
    """
    crop_bgr: numpy array (H, W, 3) in BGR. Returns predicted color string.
    color_mode: 'auto' (CNN if weights exist, else HSV), 'cnn', or 'hsv'.
    """
    if color_mode == "hsv":
        return classify_car_color_hsv(crop_bgr)

    if color_mode == "auto" and not os.path.exists(COLOR_MODEL_PATH):
        return classify_car_color_hsv(crop_bgr)

    import torch

    _, eval_tf = get_color_transforms()
    device = get_device()
    model, classes = get_color_model()
    img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    tensor = eval_tf(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        pred_idx = logits.argmax(1).item()
    return classes[pred_idx]


def compute_traffic_signal_state(car_count, person_count, color_breakdown):
    """
    Computes a simulated traffic signal decision from detection counts:
      - Blue cars trigger a priority alert
      - Pedestrians >= 2 or higher pedestrian demand requests a pedestrian walk phase
      - Otherwise vehicle green phase scales with car_count
    """
    blue_cars = sum(
        cnt for col, cnt in color_breakdown.items() if col.lower() == TARGET_COLOR.lower()
    )
    if person_count >= 2 and car_count <= 2:
        phase = "PEDESTRIAN_CROSS (GREEN_WALK)"
    elif car_count > 0:
        green_sec = min(60, 15 + car_count * 5)
        phase = f"VEHICLE_GREEN ({green_sec}s)"
    else:
        phase = "IDLE_STANDBY (FLASHING_YELLOW)"

    return {
        "signal_phase": phase,
        "blue_car_alert": blue_cars > 0,
        "blue_car_count": blue_cars,
    }


def _draw_label(annotated, text, x1, y1, color_bgr):
    """Draws a crisp label pill above (or inside) the bounding box without clipping."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = annotated.shape[:2]
    tx = max(0, min(x1, w - tw - 6))
    ty_top = y1 - th - baseline - 6
    if ty_top < 0:
        # Place label inside top of box if near top image border
        ty_top = min(h - th - baseline - 6, y1 + 2)
    cv2.rectangle(annotated, (tx, ty_top), (tx + tw + 6, ty_top + th + baseline + 4), color_bgr, -1)
    cv2.putText(
        annotated,
        text,
        (tx + 3, ty_top + th + 1),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

def _detect_boxes(image_bgr, conf, detector_mode):
    """
    Returns list of (role, x1, y1, x2, y2) where role is 'car' or 'person',
    plus the detector_kind string used.
    """
    if detector_mode == "sim_fallback":
        return _simulate_fallback_detect(image_bgr), "sim_fallback"

    try:
        detector, det_kind = get_detector(detector_mode)
    except ImportError as exc:
        if detector_mode in ("custom", "pretrained"):
            raise RuntimeError(
                "ultralytics/torch is not installed. Install dependencies or use simulation fallback."
            ) from exc
        return _simulate_fallback_detect(image_bgr), "sim_fallback"

    results = detector.predict(image_bgr, conf=conf, verbose=False)[0]
    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if det_kind == "custom":
                if cls_id == CAR_CLASS_ID:
                    detections.append(("car", x1, y1, x2, y2))
                elif cls_id == PERSON_CLASS_ID:
                    detections.append(("person", x1, y1, x2, y2))
            else:
                if cls_id in COCO_CAR_IDS:
                    detections.append(("car", x1, y1, x2, y2))
                elif cls_id == COCO_PERSON_ID:
                    detections.append(("person", x1, y1, x2, y2))
    return detections, det_kind


def _simulate_fallback_detect(image_bgr):
    """
    Pure-OpenCV contour detector used ONLY when ultralytics/torch are not
    installed and --simulate / auto fallback is active on synthetic scenes.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Detect foreground objects against asphalt road (low saturation gray) or green grass
    road_mask = (hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 55) & (hsv[:, :, 2] < 130)
    fg_mask = (~road_mask).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    h_img, w_img = image_bgr.shape[:2]
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < 500 or area > 0.45 * h_img * w_img:
            continue
        aspect = w / float(max(1, h))
        if aspect >= 1.25 and w >= 90 and h >= 45:
            detections.append(("car", x, y, x + w, y + h))
        elif aspect < 0.95 and h >= 35 and w < 60:
            detections.append(("person", x, y, x + w, y + h))
    return detections


def run_pipeline(image_bgr, conf=0.35, detector_mode="auto", color_mode="auto"):
    """Runs detection + color classification, returns (annotated_image_bgr, summary_dict)."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or could not be decoded.")

    h, w = image_bgr.shape[:2]
    detections, det_kind = _detect_boxes(image_bgr, conf=conf, detector_mode=detector_mode)

    annotated = image_bgr.copy()
    car_count = 0
    person_count = 0
    color_breakdown = {}

    for role, raw_x1, raw_y1, raw_x2, raw_y2 in detections:
        x1 = max(0, min(w - 1, raw_x1))
        y1 = max(0, min(h - 1, raw_y1))
        x2 = max(0, min(w, raw_x2))
        y2 = max(0, min(h, raw_y2))
        if x2 <= x1 or y2 <= y1:
            continue

        if role == "car":
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            car_count += 1
            color = classify_car_color(crop, color_mode=color_mode)
            color_breakdown[color] = color_breakdown.get(color, 0) + 1

            # Required rule: blue cars -> RED rectangle, all other colors -> BLUE rectangle
            rect_color = (0, 0, 255) if color.lower() == TARGET_COLOR.lower() else (255, 0, 0)  # BGR
            cv2.rectangle(annotated, (x1, y1), (x2, y2), rect_color, 2)
            _draw_label(annotated, f"car:{color}", x1, y1, rect_color)

        elif role == "person":
            person_count += 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)  # green
            _draw_label(annotated, "person", x1, y1, (0, 255, 0))

    signal_state = compute_traffic_signal_state(car_count, person_count, color_breakdown)

    summary_text = f"Cars: {car_count}  People: {person_count} | {signal_state['signal_phase']}"
    (text_w, text_h), _ = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(annotated, (5, 5), (min(w - 5, 18 + text_w), 16 + text_h), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        summary_text,
        (10, 10 + text_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    summary = {
        "car_count": car_count,
        "person_count": person_count,
        "color_breakdown": color_breakdown,
        "detector_mode_used": det_kind,
        "color_mode_used": "hsv" if (color_mode == "hsv" or not os.path.exists(COLOR_MODEL_PATH)) else "cnn",
        **signal_state,
    }
    return annotated, summary


def generate_synthetic_traffic_scene(width=960, height=540, frame_idx=0):
    """
    Generates a clean synthetic traffic-intersection frame containing:
      - Asphalt road with lane markings and crosswalk
      - Blue, red, white, and black vehicles
      - Pedestrians near the crosswalk
    """
    img = np.full((height, width, 3), (85, 85, 85), dtype=np.uint8)  # asphalt gray

    # Crosswalk stripes
    for y in range(60, height - 60, 48):
        cv2.rectangle(img, (120, y), (185, y + 24), (210, 210, 210), -1)

    # Dashed lane divider
    for x in range(230, width - 30, 70):
        cv2.rectangle(img, (x, height // 2 - 4), (x + 38, height // 2 + 4), (200, 200, 200), -1)

    # Cars (x shifts slightly with frame_idx for video/multi-frame simulation)
    shift = (frame_idx * 18) % 160
    cars = [
        (240 + shift, 110, 120, 62, (205, 70, 30)),    # blue car (BGR)
        (540 + shift, 140, 130, 64, (40, 40, 210)),    # red car (BGR)
        (330 + shift, 330, 125, 62, (235, 235, 235)),  # white car (BGR)
        (640 - shift // 2, 350, 120, 60, (215, 90, 25)),  # second blue car (BGR)
    ]
    for cx, cy, cw, ch, col in cars:
        cv2.rectangle(img, (cx, cy), (cx + cw, cy + ch), col, -1)
        # Windshield detail
        cv2.rectangle(img, (cx + int(cw * 0.6), cy + 8), (cx + int(cw * 0.82), cy + ch - 8), (60, 60, 60), -1)

    # Pedestrians near crosswalk
    people = [
        (75, 130 + (frame_idx * 8) % 40, 26, 66, (40, 190, 220)),
        (85, 310 - (frame_idx * 6) % 40, 26, 66, (180, 160, 50)),
    ]
    for px, py, pw, ph, col in people:
        cv2.rectangle(img, (px, py), (px + pw, py + ph), col, -1)
        cv2.circle(img, (px + pw // 2, py - 10), 10, (190, 180, 170), -1)

    return img


def run_on_image_file(
    image_path,
    output_path="annotated_output.jpg",
    conf=0.35,
    detector_mode="auto",
    color_mode="auto",
    save_json=None,
):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    annotated, summary = run_pipeline(
        img_bgr, conf=conf, detector_mode=detector_mode, color_mode=color_mode
    )
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, annotated)
    print("Summary:", summary)
    print("Annotated image saved to:", output_path)
    if save_json:
        _write_json_report(save_json, summary)
    return summary


def run_on_video_source(
    source,
    output_path="annotated_simulation.mp4",
    conf=0.35,
    detector_mode="auto",
    color_mode="auto",
    save_json=None,
    max_frames=300,
):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/camera source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 540)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_summaries = []
    start_t = time.time()
    frame_idx = 0
    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, summary = run_pipeline(
                frame, conf=conf, detector_mode=detector_mode, color_mode=color_mode
            )
            writer.write(annotated)
            frame_summaries.append({"frame": frame_idx, **summary})
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    elapsed = max(1e-6, time.time() - start_t)
    report = {
        "frames_processed": frame_idx,
        "processing_fps": round(frame_idx / elapsed, 2),
        "output_video": output_path,
        "frames": frame_summaries,
    }
    print(f"Processed {frame_idx} frames at {report['processing_fps']} FPS -> {output_path}")
    if save_json:
        _write_json_report(save_json, report)
    return report


def run_simulation(
    output_path="simulation_output.jpg",
    conf=0.35,
    detector_mode="sim_fallback",
    color_mode="auto",
    save_json="simulation_report.json",
):
    """Runs an end-to-end synthetic traffic signal simulation and writes outputs."""
    effective_det_mode = "sim_fallback" if detector_mode == "auto" else detector_mode
    scene_bgr = generate_synthetic_traffic_scene(frame_idx=0)
    annotated, summary = run_pipeline(
        scene_bgr, conf=conf, detector_mode=effective_det_mode, color_mode=color_mode
    )
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, annotated)
    print("Simulation Summary:", summary)
    print("Annotated simulation frame saved to:", output_path)
    if save_json:
        _write_json_report(save_json, summary)
    return summary


def _write_json_report(path, payload):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Saved JSON report to:", path)


# =====================================================================
# 4. GUI (Gradio) -- image upload/preview + annotated result
# =====================================================================

def launch_gui(share=False):
    import gradio as gr

    def gradio_infer(input_image, conf, detector_mode, color_mode):
        if input_image is None:
            return None, "Upload an image or click 'Load sample simulation scene' to begin."
        try:
            rgb_img = input_image.convert("RGB")
            img_bgr = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
            annotated_bgr, summary = run_pipeline(
                img_bgr, conf=conf, detector_mode=detector_mode, color_mode=color_mode
            )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            breakdown_lines = "\n".join(
                f"  - {c}: {n}" for c, n in summary["color_breakdown"].items()
            )
            breakdown_lines = breakdown_lines or "  - (no cars detected)"
            report = (
                f"Cars detected: {summary['car_count']}\n"
                f"People detected: {summary['person_count']}\n"
                f"Traffic Signal State: {summary['signal_phase']}\n"
                f"Blue Car Alert: {'YES' if summary['blue_car_alert'] else 'NO'}\n"
                f"Detector: {summary['detector_mode_used']} | Color: {summary['color_mode_used']}\n\n"
                f"Color breakdown:\n{breakdown_lines}\n\n"
                f"Legend: red box = blue car | blue box = other-color car | green box = person"
            )
            return annotated_rgb, report
        except Exception as exc:
            return np.array(input_image.convert("RGB")), f"Error: {exc}"

    def load_sample_scene():
        sample_bgr = generate_synthetic_traffic_scene(frame_idx=0)
        sample_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(sample_rgb)

    with gr.Blocks(title="Traffic Signal Car Color Detector") as demo:
        gr.Markdown(
            "# Car Color Detection & People Counter\n"
            "Upload a traffic-signal photo or load the synthetic simulation scene to preview detection results."
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="Input image (preview)")
            out_img = gr.Image(type="numpy", label="Annotated output")
        with gr.Row():
            conf_slider = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Confidence threshold")
            det_dropdown = gr.Dropdown(
                choices=["auto", "custom", "pretrained"], value="auto", label="Detector mode"
            )
            col_dropdown = gr.Dropdown(
                choices=["auto", "cnn", "hsv"], value="auto", label="Color classifier mode"
            )
        with gr.Row():
            sample_btn = gr.Button("Load sample simulation scene")
            run_btn = gr.Button("Run detection", variant="primary")
        out_text = gr.Textbox(label="Summary", lines=10)

        sample_btn.click(fn=load_sample_scene, inputs=None, outputs=inp)
        run_btn.click(
            fn=gradio_infer,
            inputs=[inp, conf_slider, det_dropdown, col_dropdown],
            outputs=[out_img, out_text],
        )
        inp.change(
            fn=gradio_infer,
            inputs=[inp, conf_slider, det_dropdown, col_dropdown],
            outputs=[out_img, out_text],
        )

    demo.launch(share=share)


# =====================================================================
# CLI entry point
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Car color detection & people counting pipeline")
    parser.add_argument("--train-detector", action="store_true", help="Train the YOLOv8 car/person detector")
    parser.add_argument("--train-color", action="store_true", help="Train the car color classifier")
    parser.add_argument("--image", type=str, default=None, help="Run the pipeline on a single image and save the result")
    parser.add_argument("--video", type=str, default=None, help="Run the pipeline on a video file")
    parser.add_argument("--camera", type=int, default=None, help="Run the pipeline on a camera index (e.g. 0)")
    parser.add_argument("--simulate", action="store_true", help="Run an end-to-end synthetic traffic signal simulation")
    parser.add_argument("--output", type=str, default="annotated_output.jpg", help="Output path for --image/--video/--simulate")
    parser.add_argument("--save-json", type=str, default=None, help="Optional JSON path to save detection/simulation report")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold (default: 0.35)")
    parser.add_argument("--detector-mode", choices=["auto", "custom", "pretrained"], default="auto", help="Detector weights mode")
    parser.add_argument("--color-mode", choices=["auto", "cnn", "hsv"], default="auto", help="Color classifier mode")
    parser.add_argument("--gui", action="store_true", help="Launch the Gradio GUI")
    parser.add_argument("--share", action="store_true", help="Enable public Gradio share link")
    args = parser.parse_args()

    if args.train_detector:
        train_detector()
    if args.train_color:
        train_color_classifier()
    if args.image:
        run_on_image_file(
            args.image,
            args.output,
            conf=args.conf,
            detector_mode=args.detector_mode,
            color_mode=args.color_mode,
            save_json=args.save_json,
        )
    if args.video is not None:
        out_vid = args.output if args.output != "annotated_output.jpg" else "annotated_simulation.mp4"
        run_on_video_source(
            args.video,
            output_path=out_vid,
            conf=args.conf,
            detector_mode=args.detector_mode,
            color_mode=args.color_mode,
            save_json=args.save_json,
        )
    if args.camera is not None:
        out_cam = args.output if args.output != "annotated_output.jpg" else "camera_simulation.mp4"
        run_on_video_source(
            args.camera,
            output_path=out_cam,
            conf=args.conf,
            detector_mode=args.detector_mode,
            color_mode=args.color_mode,
            save_json=args.save_json,
        )
    if args.simulate:
        out_sim = args.output if args.output != "annotated_output.jpg" else "simulation_output.jpg"
        sim_json = args.save_json or "simulation_report.json"
        run_simulation(
            output_path=out_sim,
            conf=args.conf,
            detector_mode=args.detector_mode,
            color_mode=args.color_mode,
            save_json=sim_json,
        )
    if args.gui:
        launch_gui(share=args.share)

    if not any([
        args.train_detector,
        args.train_color,
        args.image,
        args.video is not None,
        args.camera is not None,
        args.simulate,
        args.gui,
    ]):
        parser.print_help()


if __name__ == "__main__":
    main()
