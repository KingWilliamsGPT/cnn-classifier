"""
app.pipeline — OpenCV real-time capture + detection loop.

Supports four input modes:
  - **camera**  — live webcam feed (device index)
  - **video**   — pre-recorded video file
  - **image**   — single still image
  - **folder**  — directory of images (press Space to advance)

Key bindings during display:
  q — quit
  s — save current annotated frame to ``logs/``
  Space — next image (folder mode)
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.utils import (
    ROOT_DIR,
    DetectionLogger,
    FPSCounter,
    Timer,
    draw_detections,
)
from models.base_model import BaseModel, Detection

logger = logging.getLogger("waste_sorter.pipeline")

WINDOW_NAME = "Waste Sorter — Real-Time Detection"


# ══════════════════════════════════════════════════════════════════════════════
# Threaded frame capture (optional, for smoother FPS)
# ══════════════════════════════════════════════════════════════════════════════

class ThreadedCapture:
    """
    Decouples frame reading from the main inference loop using a
    background thread.  Always holds the *latest* frame so the
    detector never waits on I/O.
    """

    def __init__(self, source):
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        self._frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                self._running = False
                break
            self._frame = frame

    def read(self):
        return self._frame is not None, self._frame

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        self._cap.release()

    @property
    def isOpened(self):
        return self._running and self._cap.isOpened()


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

class RealtimePipeline:
    """
    Reads frames from a configurable source, runs ``model.detect(frame)``,
    draws bounding boxes + labels, and displays results in an OpenCV window.
    """

    def __init__(
        self,
        model: BaseModel,
        config: Dict[str, Any],
        det_logger: Optional[DetectionLogger] = None,
    ):
        self.model = model
        self.config = config
        self._det_cfg = config.get("detection", {})
        self._input_cfg = config.get("input", {})
        self._fps = FPSCounter()
        self._draw_fps = self._det_cfg.get("draw_fps", True)
        self._threaded = self._det_cfg.get("threaded_capture", False)
        self._det_logger = det_logger

    # ── Public entry point ────────────────────────────────────────────────

    def run(
        self,
        input_type: Optional[str] = None,
        source: Optional[Any] = None,
    ) -> None:
        """
        Start the detection loop.

        Parameters
        ----------
        input_type : ``"camera"`` | ``"video"`` | ``"image"`` | ``"folder"``.
                     Defaults to ``config.input.type``.
        source : device index, file path, or folder path.
                 Defaults to ``config.input.source``.
        """
        itype = input_type or self._input_cfg.get("type", "camera")
        src = source if source is not None else self._input_cfg.get("source", 0)

        dispatch = {
            "camera": self._run_stream,
            "video": self._run_stream,
            "image": self._run_image,
            "folder": self._run_folder,
        }
        handler = dispatch.get(itype)
        if handler is None:
            raise ValueError(
                f"Unknown input type '{itype}'. "
                f"Choose from: {', '.join(dispatch)}"
            )
        logger.info("Starting pipeline — mode=%s  source=%s  model=%s",
                     itype, src, self.model.name)
        handler(src)

    # ── Stream (camera / video) ───────────────────────────────────────────

    def _run_stream(self, source) -> None:
        if self._threaded:
            cap = ThreadedCapture(source)
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {source}")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        logger.info("Press 'q' to quit, 's' to save frame")

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.info("End of stream")
                    break

                annotated = self._process_frame(frame)
                cv2.imshow(WINDOW_NAME, annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    self._save_frame(annotated)
        finally:
            cap.release()
            cv2.destroyAllWindows()

    # ── Single image ──────────────────────────────────────────────────────

    def _run_image(self, source) -> None:
        path = str(source)
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {path}")

        annotated = self._process_frame(frame)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.imshow(WINDOW_NAME, annotated)
        logger.info("Press any key to close, 's' to save")
        key = cv2.waitKey(0) & 0xFF
        if key == ord("s"):
            self._save_frame(annotated)
        cv2.destroyAllWindows()

    # ── Folder of images ──────────────────────────────────────────────────

    _IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def _run_folder(self, source) -> None:
        folder = Path(source)
        if not folder.is_dir():
            raise NotADirectoryError(f"Not a directory: {source}")

        files = sorted(
            f for f in folder.rglob("*") if f.suffix.lower() in self._IMG_EXTS
        )
        if not files:
            logger.warning("No images found in %s", folder)
            return

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        logger.info(
            "Showing %d images — Space=next, 's'=save, 'q'=quit", len(files)
        )

        for i, fp in enumerate(files):
            frame = cv2.imread(str(fp))
            if frame is None:
                logger.warning("Skipping unreadable file: %s", fp)
                continue

            annotated = self._process_frame(frame)
            # Overlay filename
            cv2.putText(
                annotated,
                f"[{i + 1}/{len(files)}] {fp.name}",
                (10, annotated.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, annotated)

            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    cv2.destroyAllWindows()
                    return
                elif key == ord("s"):
                    self._save_frame(annotated)
                else:              # any other key → next image
                    break

        cv2.destroyAllWindows()

    # ── Core processing ───────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Run detection, draw results, update FPS, optionally log."""
        self._fps.tick()

        with Timer("detect", logger):
            detections = self.model.detect(frame)

        annotated = draw_detections(frame, detections)

        if self._draw_fps:
            self._fps.overlay(annotated)

        if self._det_logger:
            self._det_logger.log(detections)

        return annotated

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _save_frame(frame: np.ndarray) -> None:
        save_dir = ROOT_DIR / "logs" / "snapshots"
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = save_dir / f"frame_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        logger.info("Saved frame → %s", path)
