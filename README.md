# Waste Sorter — Real-Time Detection

Production-ready, modular waste classification & detection system built with
**OpenCV**, **TensorFlow**, and **YOLOv8**.  Classifies waste as **Organic** or
**Recyclable** in real-time from a live camera, video file, single image, or
a folder of images.

> **Original project** by Lareena Llamado, Kathy Manthey, Manuela Muñoz, Nicole Muscanell
> — refactored from a Flask + VGG16 web app into a production-grade OpenCV pipeline.

---

## Architecture

```
waste_sorter/
├── app/
│   ├── __init__.py
│   ├── pipeline.py          # OpenCV capture + main detection loop
│   ├── cli.py               # Interactive / non-interactive CLI
│   ├── utils.py             # Config loading, logging, drawing, timing
│   └── actuators.py         # Servo/motor control stubs (optional)
├── models/
│   ├── __init__.py           # Model registry & factory
│   ├── base_model.py         # Abstract BaseModel + Detection dataclass
│   ├── vgg16_classifier.py   # VGG16 transfer-learning classifier
│   ├── yolo_detector.py      # YOLOv8 Nano end-to-end detector
│   └── mobilenet_classifier.py  # MobileNetV3-Small lightweight classifier
├── data/
│   ├── __init__.py
│   ├── loader.py             # Dataset loading & batching utilities
│   └── augment.py            # Data augmentation (ImageDataGenerator)
├── scripts/
│   ├── train.py              # Training entry-point
│   └── evaluate.py           # Evaluation entry-point
├── configs/
│   └── config.yaml           # All hyperparameters & paths
├── Resources/
│   └── Dataset/              # Kaggle waste classification images
│       ├── Train/ (O/, R/)
│       └── Test/  (O/, R/)
├── logs/                     # Training logs, eval reports, snapshots
├── requirements.txt
├── Makefile
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
# Python 3.12 recommended
make install+
```

### 2. Run the real-time demo

```bash
# Interactive mode (prompts for model & source)
uv run python -m app.cli
# — or —
make run

# Non-interactive examples 
uv run python -m app.cli --model yolo   --input camera --source 0
uv run python -m app.cli --model vgg16  --input image  --source photo.jpg
uv run python -m app.cli --model mobilenet --input folder --source Resources/Dataset/Test/O
```

### 3. Train a model

```bash
uv run python -m scripts.train --model vgg16 --epochs 30
# — or —
make train MODEL=vgg16
```

### 4. Evaluate a model

```bash
uv run python -m scripts.evaluate --model vgg16
# — or —
make evaluate MODEL=vgg16
```

---

## Models

| Model | Type | Speed (CPU) | Accuracy | Notes |
|-------|------|-------------|----------|-------|
| **YOLOv8 Nano** | End-to-end detector | ~30–60 FPS | Varies* | Native bounding boxes, pretrained on COCO |
| **VGG16** | Classifier + contour detection | ~5–15 FPS | ~0.94 AUC | Original project weights included |
| **MobileNetV3-Small** | Classifier + contour detection | ~15–30 FPS | Train required | Lightweight, edge-friendly |

\* YOLO ships with COCO weights mapped to waste categories.  Fine-tune on [TACO](https://tacodataset.org/) for best results.

---

## Configuration

All settings are in [`configs/config.yaml`](configs/config.yaml):

| Key | Description | Default |
|-----|-------------|---------|
| `model` | Active model name | `"yolo"` |
| `dataset.train_dir` | Training data path | `Resources/Dataset/Train` |
| `dataset.test_dir` | Test data path | `Resources/Dataset/Test` |
| `input.type` | `camera` / `video` / `image` / `folder` | `camera` |
| `input.source` | Device index or file path | `0` |
| `training.epochs` | Max training epochs | `20` |
| `training.batch_size` | Batch size | `32` |
| `training.learning_rate` | Learning rate | `0.001` |
| `detection.confidence_threshold` | Min confidence to display | `0.45` |
| `detection.contour_min_area` | Min contour area (px²) for ROI extraction | `3000` |
| `detection.threaded_capture` | Decouple capture from inference | `false` |

---

## Adding a New Model

Adding a new model requires **zero changes** to the CLI or pipeline:

### Step 1 — Create the model class

```python
# models/my_model.py
from models.base_model import BaseModel, Detection

class MyModel(BaseModel):
    name = "my_model"

    def __init__(self, config):
        ...

    def train(self, train_dir, val_dir=None, config=None):
        ...

    def evaluate(self, test_dir, config=None):
        ...

    def predict(self, image):
        ...  # → (label, confidence)

    def detect(self, frame):
        ...  # → List[Detection]
```

### Step 2 — Register it

```python
# models/__init__.py  (inside _register_models)
from models.my_model import MyModel
MODEL_REGISTRY["my_model"] = MyModel
```

### Step 3 — Done

```bash
uv run python -m app.cli --model my_model --input camera --source 0
```

---

## Key Bindings (during OpenCV display)

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save current annotated frame to `logs/snapshots/` |
| `Space` | Next image (folder mode) |

---

## The Data

The dataset is available on [Kaggle](https://www.kaggle.com/techsash/waste-classification-data)
and has over 22,500 images (85/15 train/test split) in two classes:
**O** (Organic) and **R** (Recyclable).

---

## License

MIT
