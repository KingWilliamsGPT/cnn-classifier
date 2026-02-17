"""
data.augment — Data augmentation utilities.
"""

from __future__ import annotations

from typing import Any, Dict


def get_augmentation_generator(config: Dict[str, Any]):
    """
    Build a Keras ``ImageDataGenerator`` with augmentation parameters.

    Parameters
    ----------
    config : dict with optional keys
        ``zoom_range``, ``rotation_range``, ``horizontal_flip``,
        ``vertical_flip``, ``width_shift_range``, ``height_shift_range``,
        ``shear_range``, ``brightness_range``, ``fill_mode``.
        Unspecified keys use sensible defaults for waste imagery.

    Returns
    -------
    ``ImageDataGenerator`` instance (rescale 1/255 always applied).
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    return ImageDataGenerator(
        rescale=1.0 / 255,
        zoom_range=config.get("zoom_range", 0.4),
        rotation_range=config.get("rotation_range", 15),
        horizontal_flip=config.get("horizontal_flip", True),
        vertical_flip=config.get("vertical_flip", True),
        width_shift_range=config.get("width_shift_range", 0.1),
        height_shift_range=config.get("height_shift_range", 0.1),
        shear_range=config.get("shear_range", 0.1),
        brightness_range=config.get("brightness_range", [0.8, 1.2]),
        fill_mode=config.get("fill_mode", "nearest"),
    )
