"""
models.yolo_detector — YOLOv8 Nano real-time waste detector.

Uses the ``ultralytics`` library for inference.  By default ships with
pretrained COCO weights and maps COCO food / container classes to
Organic / Recyclable.  For best results, fine-tune on an annotated waste
dataset (e.g. `TACO <https://tacodataset.org/>`_).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from models.base_model import BaseModel, Detection

logger = logging.getLogger("waste_sorter.models.yolo")


class YOLODetector(BaseModel):
    """
    End-to-end object detector powered by YOLOv8 (Ultralytics).

    ``detect()`` runs native YOLO inference — no contour extraction needed.
    Achieves 30-60+ FPS on a modern GPU with the Nano variant.
    """

    name = "yolo"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._model_cfg = config.get("yolo", {})
        self._det_cfg = config.get("detection", {})
        self._img_size = self._model_cfg.get("image_size", [640, 640])
        self._conf = self._det_cfg.get("confidence_threshold", 0.45)
        self._iou = self._det_cfg.get("nms_threshold", 0.45)

        # COCO class id → waste label mapping
        self._coco_map: Dict[int, str] = {
            int(k): v
            for k, v in self._model_cfg.get("coco_waste_map", {}).items()
        }

        self._model = None
        self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────

    def _load_model(self) -> None:
        from ultralytics import YOLO

        weights = self._model_cfg.get("weights_path", "yolov8n.pt")
        from app.utils import ROOT_DIR
        full_path = ROOT_DIR / weights

        if full_path.exists():
            self._model = YOLO(str(full_path))
            logger.info("Loaded YOLO weights from %s", full_path)
        else:
            # Download pretrained from Ultralytics hub
            logger.info("Downloading pretrained %s …", weights)
            self._model = YOLO(weights)
            logger.info("YOLOv8 model ready (%s)", weights)

    # ── BaseModel interface ───────────────────────────────────────────────

    def train(
        self,
        train_dir: str | Path,
        val_dir: str | Path | None = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Fine-tune YOLOv8 on a YOLO-format dataset.

        The training directory must follow the YOLO annotation layout::

            dataset/
              images/
                train/
                val/
              labels/
                train/
                val/
              data.yaml

        Since the existing Kaggle dataset only has class-level labels (no
        bounding-box annotations), full fine-tuning requires an annotated
        waste dataset such as `TACO <https://tacodataset.org/>`_.

        For quick transfer-learning from COCO, you can simply run
        inference with the default ``coco_waste_map`` in ``config.yaml``.
        """
        cfg = config or self.config
        t = cfg.get("training", {})
        epochs = t.get("epochs", 20)
        batch = t.get("batch_size", 16)
        img_sz = self._img_size[0] if isinstance(self._img_size, list) else self._img_size

        data_yaml = Path(train_dir) / "data.yaml"
        if not data_yaml.exists():
            raise FileNotFoundError(
                f"YOLO training requires a data.yaml at {data_yaml}. "
                "See https://docs.ultralytics.com/datasets/ for the format."
            )

        results = self._model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=img_sz,
            batch=batch,
            project=str(Path(cfg.get("logging", {}).get("csv_path", "logs")) / "yolo_train"),
            exist_ok=True,
        )
        logger.info("YOLO training complete")
        return results

    def evaluate(
        self,
        test_dir: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run YOLO validation.  Requires YOLO-format annotations."""
        cfg = config or self.config
        data_yaml = Path(test_dir) / "data.yaml"
        if not data_yaml.exists():
            logger.warning(
                "No data.yaml found at %s — running inference-only evaluation.",
                test_dir,
            )
            return {"note": "YOLO val requires data.yaml with annotations."}

        metrics = self._model.val(data=str(data_yaml))
        return {
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
        }

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Run YOLO on a single image and return the top detection as
        ``(label, confidence)``.  Falls back to ``("Unknown", 0.0)``
        if nothing is detected.
        """
        dets = self.detect(image)
        if dets:
            best = max(dets, key=lambda d: d.confidence)
            return best.label, best.confidence
        return "Unknown", 0.0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Native YOLOv8 end-to-end detection.

        Runs the model, filters results through ``coco_waste_map`` (keeping
        only relevant waste-related classes), and returns ``Detection``
        objects with bounding boxes.
        """
        results = self._model(
            frame,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._img_size[0] if isinstance(self._img_size, list) else self._img_size,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Map COCO class → waste label (ignore unmapped classes)
            label = self._coco_map.get(cls_id)
            if label is None:
                continue

            # xyxy → (x, y, w, h)
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            detections.append(Detection(
                bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                label=label,
                confidence=conf,
            ))

        return detections
