"""
app.utils — Shared helpers: configuration loading, logging, drawing, timing.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import yaml

# ── Project root (two levels up from this file) ──────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent


# ── Configuration ─────────────────────────────────────────────────────────────

def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML configuration.  Resolves relative paths against project root."""
    if path is None:
        path = str(ROOT_DIR / "configs" / "config.yaml")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """Create a project-wide logger with console + file output."""
    log_dir = ROOT_DIR / config.get("logging", {}).get("csv_path", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    level_name = config.get("logging", {}).get("level", "INFO")
    level = getattr(logging, level_name.upper(), logging.INFO)

    logger = logging.getLogger("waste_sorter")
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_dir / "waste_sorter.log", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ── Drawing ───────────────────────────────────────────────────────────────────

# Default colours per class label (BGR format)
CLASS_COLORS: Dict[str, tuple] = {
    "Organic":     (0, 180, 0),    # green
    "Recyclable":  (255, 140, 0),  # blue-ish orange
}

DEFAULT_COLOR = (0, 255, 255)  # yellow fallback


def draw_detections(
    frame: np.ndarray,
    detections: list,
    class_colors: Optional[Dict[str, tuple]] = None,
) -> np.ndarray:
    """Draw bounding boxes + labels on *frame* (in-place) and return it."""
    colors = class_colors or CLASS_COLORS
    for det in detections:
        x, y, w, h = det.bbox
        colour = colors.get(det.label, DEFAULT_COLOR)
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        text = f"{det.label} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), colour, -1)
        cv2.putText(
            frame, text, (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return frame


# ── FPS Counter ───────────────────────────────────────────────────────────────

class FPSCounter:
    """Computes an exponentially-smoothed frames-per-second value."""

    def __init__(self, smoothing: float = 0.9):
        self._smoothing = smoothing
        self._prev: Optional[float] = None
        self._fps: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._prev is not None:
            instant = 1.0 / max(now - self._prev, 1e-9)
            self._fps = self._smoothing * self._fps + (1 - self._smoothing) * instant
        self._prev = now
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw the current FPS value on the top-left corner of *frame*."""
        text = f"FPS: {self._fps:.1f}"
        cv2.putText(
            frame, text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
        )
        return frame


# ── Timer ─────────────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer for profiling blocks."""

    def __init__(self, label: str = "", logger: Optional[logging.Logger] = None):
        self.label = label
        self.logger = logger
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._start
        if self.logger:
            self.logger.debug("%s took %.4f s", self.label, self.elapsed)


# ── CSV Detection Logger ─────────────────────────────────────────────────────

class DetectionLogger:
    """Appends per-frame detection results to a CSV file."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["frame", "x", "y", "w", "h", "label", "confidence"])
        self._frame_idx = 0

    def log(self, detections: list) -> None:
        for det in detections:
            x, y, w, h = det.bbox
            self._writer.writerow([
                self._frame_idx, x, y, w, h, det.label, f"{det.confidence:.4f}",
            ])
        self._frame_idx += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
