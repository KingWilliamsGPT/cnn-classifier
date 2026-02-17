"""
models — Model registry and factory.

To add a new model:
  1. Create ``models/my_model.py`` with a class inheriting ``BaseModel``.
  2. Import it below and add an entry to ``MODEL_REGISTRY``.
  3. Done — the CLI and pipeline will pick it up automatically.
"""

from __future__ import annotations

from typing import Any, Dict, Type

from models.base_model import BaseModel, Detection

# ── Registry ──────────────────────────────────────────────────────────────────

MODEL_REGISTRY: Dict[str, Type[BaseModel]] = {}


def _register_models() -> None:
    """Populate the registry.  Imports are deferred to avoid pulling in
    heavy frameworks (TensorFlow, ultralytics) at module load time."""
    # VGG16
    from models.vgg16_classifier import VGG16Classifier
    MODEL_REGISTRY["vgg16"] = VGG16Classifier

    # YOLOv8
    from models.yolo_detector import YOLODetector
    MODEL_REGISTRY["yolo"] = YOLODetector

    # MobileNetV3
    from models.mobilenet_classifier import MobileNetClassifier
    MODEL_REGISTRY["mobilenet"] = MobileNetClassifier


def get_model(name: str, config: Dict[str, Any]) -> BaseModel:
    """
    Instantiate a model by name.

    Parameters
    ----------
    name : key in ``MODEL_REGISTRY`` (e.g. ``"yolo"``, ``"vgg16"``).
    config : full parsed config dict.

    Returns
    -------
    An instance of the requested model, ready for ``detect()`` / ``predict()``.

    Raises
    ------
    ValueError : if *name* is not found in the registry.
    """
    if not MODEL_REGISTRY:
        _register_models()

    cls = MODEL_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model '{name}'. Available models: {available}"
        )
    return cls(config)


def available_models() -> list[str]:
    """Return the names of all registered models."""
    if not MODEL_REGISTRY:
        _register_models()
    return sorted(MODEL_REGISTRY.keys())


__all__ = [
    "BaseModel",
    "Detection",
    "MODEL_REGISTRY",
    "get_model",
    "available_models",
]
