"""
models.mobilenet_classifier — MobileNetV3-Small waste classifier.

A lightweight, fast alternative to VGG16.  ~5× faster inference on CPU
while retaining competitive accuracy for binary (Organic / Recyclable)
classification.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from models.base_model import BaseModel, Detection

logger = logging.getLogger("waste_sorter.models.mobilenet")

_tf = None
_keras = None


def _ensure_tf():
    global _tf, _keras
    if _tf is None:
        import tensorflow as tf
        _tf = tf
        _keras = tf.keras


class MobileNetClassifier(BaseModel):
    """
    Binary waste classifier on a frozen MobileNetV3-Small backbone.

    Much faster than VGG16 (~5× on CPU, ~3× on GPU) with only a modest
    accuracy trade-off, making it ideal for real-time deployment on
    edge devices.
    """

    name = "mobilenet"

    CLASS_NAMES = ["Organic", "Recyclable"]

    def __init__(self, config: Dict[str, Any]):
        _ensure_tf()
        self.config = config
        self._model_cfg = config.get("mobilenet", {})
        self._img_size = tuple(self._model_cfg.get("image_size", [224, 224]))
        self._det_cfg = config.get("detection", {})
        self._model = None
        self._build_model()
        self._try_load_weights()

    # ── Architecture ──────────────────────────────────────────────────────

    def _build_model(self) -> None:
        layers = _keras.layers

        base = _keras.applications.MobileNetV3Small(
            include_top=False,
            weights="imagenet",
            input_shape=(*self._img_size, 3),
            include_preprocessing=False,
        )
        if self._model_cfg.get("freeze_base", True):
            for layer in base.layers:
                layer.trainable = False

        head_units = self._model_cfg.get("head", {}).get("dense_units", [256])
        dropout = self._model_cfg.get("head", {}).get("dropout", 0.3)

        x = layers.GlobalAveragePooling2D()(base.output)
        for units in head_units:
            x = layers.Dense(units, activation="relu")(x)
            x = layers.Dropout(dropout)(x)
        output = layers.Dense(len(self.CLASS_NAMES), activation="softmax")(x)

        self._model = _keras.Model(inputs=base.input, outputs=output)
        logger.info(
            "MobileNetV3-Small model built — %d params (%d trainable)",
            self._model.count_params(),
            sum(int(_tf.size(w)) for w in self._model.trainable_weights),
        )

    def _try_load_weights(self) -> None:
        weights_path = self._model_cfg.get(
            "weights_path", "Resources/Model/mobilenet_weights.h5"
        )
        from app.utils import ROOT_DIR
        full_path = ROOT_DIR / weights_path
        if full_path.exists():
            self._model.load_weights(str(full_path))
            logger.info("Loaded MobileNet weights from %s", full_path)
        else:
            logger.warning(
                "Weights not found at %s — model is untrained. Run `make train` first.",
                full_path,
            )

    # ── BaseModel interface ───────────────────────────────────────────────

    def train(
        self,
        train_dir: str | Path,
        val_dir: str | Path | None = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        cfg = config or self.config
        t = cfg.get("training", {})
        lr = t.get("learning_rate", 1e-3)
        epochs = t.get("epochs", 20)
        batch_size = t.get("batch_size", 32)
        patience = t.get("patience", 5)
        val_split = t.get("val_split", 0.2)

        self._model.compile(
            optimizer=_keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=[_keras.metrics.AUC(name="auc"), "accuracy"],
        )

        from data.loader import get_train_val_generators
        train_gen, val_gen = get_train_val_generators(
            train_dir,
            image_size=self._img_size,
            batch_size=batch_size,
            val_split=val_split,
            augment=True,
        )

        from app.utils import ROOT_DIR
        log_dir = ROOT_DIR / cfg.get("logging", {}).get("csv_path", "logs")
        log_dir.mkdir(parents=True, exist_ok=True)

        weights_out = ROOT_DIR / self._model_cfg.get(
            "weights_path", "Resources/Model/mobilenet_weights.h5"
        )
        weights_out.parent.mkdir(parents=True, exist_ok=True)

        callbacks = [
            _keras.callbacks.EarlyStopping(
                monitor="val_auc", patience=patience,
                mode="max", restore_best_weights=True,
            ),
            _keras.callbacks.ModelCheckpoint(
                str(weights_out),
                monitor="val_auc", mode="max",
                save_best_only=True, save_weights_only=True,
            ),
            _keras.callbacks.CSVLogger(str(log_dir / "mobilenet_training.csv")),
        ]
        if cfg.get("logging", {}).get("tensorboard", False):
            callbacks.append(
                _keras.callbacks.TensorBoard(log_dir=str(log_dir / "tb_mobilenet"))
            )

        history = self._model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
        )
        logger.info(
            "Training complete — final val_auc: %.4f",
            max(history.history.get("val_auc", [0])),
        )
        return history

    def evaluate(
        self,
        test_dir: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.config
        batch_size = cfg.get("training", {}).get("batch_size", 32)

        from data.loader import load_dataset_keras
        test_gen = load_dataset_keras(
            test_dir,
            image_size=self._img_size,
            batch_size=batch_size,
            augment=False,
        )

        results = self._model.evaluate(test_gen, return_dict=True)
        logger.info("Evaluation — %s", results)

        test_gen.reset()
        preds = self._model.predict(test_gen)
        pred_labels = np.argmax(preds, axis=1)
        true_labels = test_gen.classes

        from sklearn.metrics import classification_report
        report = classification_report(
            true_labels, pred_labels,
            target_names=self.CLASS_NAMES,
            output_dict=True,
        )
        return {**results, "classification_report": report}

    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        preprocessed = self._preprocess(image)
        probs = self._model.predict(preprocessed, verbose=0)[0]
        idx = int(np.argmax(probs))
        return self.CLASS_NAMES[idx], float(probs[idx])

    def detect(self, frame: np.ndarray) -> List[Detection]:
        min_area = self._det_cfg.get("contour_min_area", 3000)
        conf_thresh = self._det_cfg.get("confidence_threshold", 0.45)
        nms_thresh = self._det_cfg.get("nms_threshold", 0.45)

        dets = self._contour_detect(
            frame, self.predict,
            min_area=min_area,
            confidence_threshold=conf_thresh,
            merge_overlap=nms_thresh,
        )
        if not dets:
            dets = self._whole_frame_fallback(frame, self.predict, conf_thresh)
        return dets

    # ── Internal ──────────────────────────────────────────────────────────

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self._img_size[1], self._img_size[0]))
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)
