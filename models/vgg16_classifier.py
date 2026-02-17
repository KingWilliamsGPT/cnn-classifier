"""
models.vgg16_classifier — VGG16-based binary waste classifier.

Migrated from the original project's ``main.py`` and ``final_model.ipynb``.
The existing ``final_model_weights.hdf5`` is fully compatible.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from models.base_model import BaseModel, Detection

logger = logging.getLogger("waste_sorter.models.vgg16")

# Lazy-loaded to avoid heavy TF import at module level
_tf = None
_keras = None


def _ensure_tf():
    global _tf, _keras
    if _tf is None:
        import tensorflow as tf
        _tf = tf
        _keras = tf.keras


class VGG16Classifier(BaseModel):
    """
    Binary waste classifier built on a frozen VGG16 backbone with a
    custom dense head.  Matches the original project architecture exactly
    so that ``final_model_weights.hdf5`` can be loaded directly.
    """

    name = "vgg16"

    # Class labels in the order used by the original training notebook
    CLASS_NAMES = ["Organic", "Recyclable"]

    def __init__(self, config: Dict[str, Any]):
        _ensure_tf()
        self.config = config
        self._model_cfg = config.get("vgg16", {})
        self._img_size = tuple(self._model_cfg.get("image_size", [180, 180]))
        self._det_cfg = config.get("detection", {})
        self._model = None
        self._build_model()
        self._try_load_weights()

    # ── Architecture (mirrors final_model.ipynb exactly) ──────────────────
    #
    # Saved weights expect exactly 13 layers in this order:
    #   [0] vgg16  [1] dropout  [2] flatten  [3] batch_normalization
    #   [4] dense(5000)  [5] batch_normalization_1  [6] dropout_1
    #   [7] dense_1(1000)  [8] batch_normalization_2  [9] dropout_2
    #   [10] dense_2(500)  [11] dropout_3  [12] dense_3(2, softmax)

    def _build_model(self) -> None:
        layers = _keras.layers

        # Build VGG16 as a nested sub-model so it appears as a single
        # "vgg16" layer in the outer model — matches the original checkpoint.
        base = _keras.applications.VGG16(
            include_top=False,
            weights="imagenet",
            input_shape=(*self._img_size, 3),
        )
        if self._model_cfg.get("freeze_base", True):
            for layer in base.layers:
                layer.trainable = False

        head_units = self._model_cfg.get("head", {}).get("dense_units", [5000, 1000, 500])
        dropout = self._model_cfg.get("head", {}).get("dropout", 0.2)

        inp = layers.Input(shape=(*self._img_size, 3))
        x = base(inp)                          # [0] vgg16
        x = layers.Dropout(dropout)(x)         # [1] dropout
        x = layers.Flatten()(x)                # [2] flatten
        x = layers.BatchNormalization()(x)     # [3] batch_normalization
        x = layers.Dense(head_units[0], activation="relu")(x)   # [4] dense
        x = layers.BatchNormalization()(x)     # [5] batch_normalization_1
        x = layers.Dropout(dropout)(x)         # [6] dropout_1
        x = layers.Dense(head_units[1], activation="relu")(x)   # [7] dense_1
        x = layers.BatchNormalization()(x)     # [8] batch_normalization_2
        x = layers.Dropout(dropout)(x)         # [9] dropout_2
        x = layers.Dense(head_units[2], activation="relu")(x)   # [10] dense_2
        x = layers.Dropout(dropout)(x)         # [11] dropout_3
        output = layers.Dense(len(self.CLASS_NAMES), activation="softmax")(x)  # [12] dense_3

        self._model = _keras.Model(inputs=inp, outputs=output)
        logger.info("VGG16 model built — %d params", self._model.count_params())

    def _try_load_weights(self) -> None:
        weights_path = self._model_cfg.get("weights_path", "final_model_weights.hdf5")
        from app.utils import ROOT_DIR
        full_path = ROOT_DIR / weights_path
        if full_path.exists():
            self._model.load_weights(str(full_path))
            logger.info("Loaded weights from %s", full_path)
        else:
            logger.warning("Weights not found at %s — model is untrained", full_path)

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
            metrics=[_keras.metrics.AUC(name="auc")],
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

        callbacks = [
            _keras.callbacks.EarlyStopping(
                monitor="val_auc", patience=patience,
                mode="max", restore_best_weights=True,
            ),
            _keras.callbacks.ModelCheckpoint(
                str(ROOT_DIR / "final_model_weights.hdf5"),
                monitor="val_auc", mode="max", save_best_only=True,
                save_weights_only=True,
            ),
            _keras.callbacks.CSVLogger(str(log_dir / "vgg16_training.csv")),
        ]
        if cfg.get("logging", {}).get("tensorboard", False):
            callbacks.append(
                _keras.callbacks.TensorBoard(log_dir=str(log_dir / "tb_vgg16"))
            )

        history = self._model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
        )
        logger.info("Training complete — final val_auc: %.4f", max(history.history.get("val_auc", [0])))
        return history

    def evaluate(
        self,
        test_dir: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.config
        t = cfg.get("training", {})
        batch_size = t.get("batch_size", 32)

        from data.loader import load_dataset_keras
        test_gen = load_dataset_keras(
            test_dir,
            image_size=self._img_size,
            batch_size=batch_size,
            augment=False,
        )

        results = self._model.evaluate(test_gen, return_dict=True)
        logger.info("Evaluation — %s", results)

        # Classification report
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
        """Classify a single BGR image.  Returns (label, confidence)."""
        preprocessed = self._preprocess(image)
        probs = self._model.predict(preprocessed, verbose=0)[0]
        idx = int(np.argmax(probs))
        return self.CLASS_NAMES[idx], float(probs[idx])

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect waste objects via contour-based ROI extraction + VGG16
        classification on each region.  Falls back to whole-frame
        classification if no contours are found.
        """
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
        """Resize, normalise, expand dims — matches original inference code."""
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self._img_size[1], self._img_size[0]))
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)
