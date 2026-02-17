"""
models.base_model — Abstract base class for all waste-sorter models.

Every model must implement: train(), evaluate(), predict(), detect().
Classifier-only models can use the built-in ``_contour_detect`` helper
to produce bounding-box detections from a simple classification function.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("waste_sorter.models")


# ── Detection result ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single detected object in a frame."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in pixels
    label: str
    confidence: float


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseModel(ABC):
    """
    Contract that every waste-sorter model must satisfy.

    Subclasses only need to implement the four abstract methods.
    Adding a new model requires **zero** changes to the CLI or the
    OpenCV pipeline — just register the class in ``models/__init__.py``.
    """

    name: str = "base"

    # ── Abstract interface ────────────────────────────────────────────────

    @abstractmethod
    def train(
        self,
        train_dir: str | Path,
        val_dir: str | Path | None = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Train (or fine-tune) the model.  Return a history/metrics object."""
        ...

    @abstractmethod
    def evaluate(
        self,
        test_dir: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate on a held-out test set.  Return a metrics dict."""
        ...

    @abstractmethod
    def predict(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Classify a single image (already in BGR / OpenCV format).

        Returns
        -------
        (label, confidence)
        """
        ...

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect objects in *frame* (BGR, any size).

        Returns a list of ``Detection`` instances with bounding boxes,
        class labels, and confidence scores.
        """
        ...

    # ── Shared helpers for classifier-based models ────────────────────────

    def _contour_detect(
        self,
        frame: np.ndarray,
        classify_fn: Callable[[np.ndarray], Tuple[str, float]],
        *,
        min_area: int = 3000,
        confidence_threshold: float = 0.45,
        merge_overlap: float = 0.45,
    ) -> List[Detection]:
        """
        Generic object-localisation for *classifier-only* models.

        Pipeline:
        1.  Convert to grayscale → GaussianBlur → adaptive threshold
        2.  Morphological close to fill gaps
        3.  Find external contours, filter by ``min_area``
        4.  Classify each ROI with ``classify_fn``
        5.  Apply non-max suppression to reduce duplicate boxes

        Parameters
        ----------
        frame : BGR image
        classify_fn : callable ``(bgr_crop) -> (label, confidence)``
        min_area : minimum contour area in pixels²
        confidence_threshold : discard predictions below this
        merge_overlap : IoU threshold for NMS

        Returns
        -------
        List[Detection]
        """
        h_frame, w_frame = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        # Adaptive threshold handles varying illumination
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=25, C=8,
        )

        # Close small gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        raw: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)

            # Pad the crop a bit for better classification
            pad = 10
            x1 = max(x - pad, 0)
            y1 = max(y - pad, 0)
            x2 = min(x + w + pad, w_frame)
            y2 = min(y + h + pad, h_frame)
            roi = frame[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            label, conf = classify_fn(roi)
            if conf >= confidence_threshold:
                raw.append(Detection(bbox=(x, y, w, h), label=label, confidence=conf))

        # ── Non-max suppression ───────────────────────────────────────────
        if not raw:
            return raw
        return self._nms(raw, merge_overlap)

    @staticmethod
    def _nms(detections: List[Detection], iou_thresh: float) -> List[Detection]:
        """Simple greedy NMS based on confidence score."""
        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        scores = np.array([d.confidence for d in detections], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = boxes[:, 2] * boxes[:, 3]

        order = scores.argsort()[::-1]
        keep: List[int] = []

        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return [detections[i] for i in keep]

    # ── Whole-frame fallback for classifiers ──────────────────────────────

    def _whole_frame_fallback(
        self,
        frame: np.ndarray,
        classify_fn: Callable[[np.ndarray], Tuple[str, float]],
        confidence_threshold: float = 0.45,
    ) -> List[Detection]:
        """
        If contour detection finds nothing, classify the whole frame
        and return a single detection covering the full image.
        """
        label, conf = classify_fn(frame)
        if conf >= confidence_threshold:
            h, w = frame.shape[:2]
            return [Detection(bbox=(0, 0, w, h), label=label, confidence=conf)]
        return []
