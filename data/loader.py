"""
data.loader — Dataset loading, preprocessing, and batching utilities.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("waste_sorter.data")


# ── Keras-based directory loader (for TF models) ─────────────────────────────

def load_dataset_keras(
    data_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = False,
    val_split: float = 0.0,
    subset: Optional[str] = None,
    seed: int = 42,
    class_mode: str = "categorical",
    augmentation_config: Optional[Dict[str, Any]] = None,
):
    """
    Load a directory-based dataset using ``ImageDataGenerator``.

    Parameters
    ----------
    data_dir : root that contains one sub-folder per class (e.g. ``O/``, ``R/``).
    image_size : target (height, width).
    batch_size : images per batch.
    augment : apply data augmentation (only for training).
    val_split : fraction for validation (0 → no split).
    subset : ``"training"`` or ``"validation"`` when ``val_split > 0``.
    seed : random seed for reproducibility.
    class_mode : Keras class mode (``"categorical"``, ``"binary"``).
    augmentation_config : dict of augmentation params forwarded to
        ``data.augment.get_augmentation_generator``.

    Returns
    -------
    ``DirectoryIterator`` (Keras generator) yielding ``(batch_x, batch_y)``.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if augment:
        from data.augment import get_augmentation_generator
        datagen = get_augmentation_generator(augmentation_config or {})
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255)

    params: Dict[str, Any] = dict(
        target_size=image_size,
        batch_size=batch_size,
        class_mode=class_mode,
        seed=seed,
    )
    if val_split > 0.0:
        datagen.validation_split = val_split  # type: ignore[attr-defined]
        params["subset"] = subset

    gen = datagen.flow_from_directory(str(data_dir), **params)
    logger.info(
        "Loaded %d images (%d classes) from %s",
        gen.samples, gen.num_classes, data_dir,
    )
    return gen


# ── Single image loader ──────────────────────────────────────────────────────

def load_single_image(
    path: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
) -> np.ndarray:
    """
    Load, resize, and optionally normalise a single image.

    Returns
    -------
    np.ndarray of shape ``(H, W, 3)`` in RGB order.
    """
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size[1], image_size[0]))
    if normalize:
        img = img.astype(np.float32) / 255.0
    return img


# ── Directory image generator ────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def load_directory_images(
    dir_path: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
) -> Generator[Tuple[Path, np.ndarray], None, None]:
    """Yield ``(file_path, image_array)`` for every image in *dir_path*."""
    root = Path(dir_path)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")
    for fp in sorted(root.rglob("*")):
        if fp.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                img = load_single_image(fp, image_size, normalize)
                yield fp, img
            except Exception as exc:
                logger.warning("Skipping %s: %s", fp, exc)


# ── Train / test split helper ────────────────────────────────────────────────

def get_train_val_generators(
    train_dir: str | Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    val_split: float = 0.2,
    augment: bool = True,
    augmentation_config: Optional[Dict[str, Any]] = None,
):
    """
    Convenience function returning ``(train_gen, val_gen)`` from a single
    training directory, using Keras ``validation_split``.
    """
    train_gen = load_dataset_keras(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        augment=augment,
        val_split=val_split,
        subset="training",
        augmentation_config=augmentation_config,
    )
    val_gen = load_dataset_keras(
        train_dir,
        image_size=image_size,
        batch_size=batch_size,
        augment=False,
        val_split=val_split,
        subset="validation",
    )
    return train_gen, val_gen
