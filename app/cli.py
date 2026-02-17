"""
app.cli — Interactive command-line interface for the Waste Sorter.

Usage::

    # Interactive (prompts for model / source)
    python -m app.cli

    # Non-interactive
    python -m app.cli --model yolo --input camera --source 0
    python -m app.cli --model vgg16 --input image --source photo.jpg
    python -m app.cli --model mobilenet --input folder --source Resources/Dataset/Test/O

"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

# ── Bootstrap project root on sys.path ────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.utils import DetectionLogger, ROOT_DIR, load_config, setup_logging


def _interactive_select(prompt: str, options: list[str]) -> str:
    """Simple numbered menu — no external dependency."""
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    while True:
        raw = input("→ ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        # Also accept the option text itself
        if raw in options:
            return raw
        print("  Invalid choice, try again.")


def _interactive_input(prompt: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    raw = input(f"{prompt}{hint}: ").strip()
    return raw or default


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="waste_sorter",
        description="Waste Sorter — Real-Time Detection CLI",
    )
    parser.add_argument(
        "--model", "-m",
        help="Model name (vgg16, yolo, mobilenet)",
    )
    parser.add_argument(
        "--input", "-i", dest="input_type",
        choices=["camera", "video", "image", "folder"],
        help="Input type",
    )
    parser.add_argument(
        "--source", "-s",
        help="Source: device index (0, 1 …) or file/folder path",
    )
    parser.add_argument(
        "--config", "-c",
        default=str(ROOT_DIR / "configs" / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--confidence", type=float,
        help="Override confidence threshold (0-1)",
    )
    parser.add_argument(
        "--log", action="store_true",
        help="Log detections to CSV in logs/",
    )
    args = parser.parse_args(argv)

    # ── Load configuration ────────────────────────────────────────────────
    config = load_config(args.config)
    logger = setup_logging(config)
    logger.info("Waste Sorter CLI starting")

    # ── Resolve model ─────────────────────────────────────────────────────
    from models import available_models, get_model

    model_name = args.model
    if not model_name:
        model_name = _interactive_select(
            "Select a model:", available_models(),
        )
    logger.info("Selected model: %s", model_name)

    # ── Resolve input type ────────────────────────────────────────────────
    input_type = args.input_type
    if not input_type:
        input_type = _interactive_select(
            "Select input type:", ["camera", "video", "image", "folder"],
        )

    # ── Resolve source ────────────────────────────────────────────────────
    source = args.source
    if source is None:
        if input_type == "camera":
            source = _interactive_input("Camera device index", "0")
        elif input_type == "video":
            source = _interactive_input("Path to video file")
        elif input_type == "image":
            source = _interactive_input("Path to image file")
        elif input_type == "folder":
            source = _interactive_input("Path to image folder")

    # Coerce camera index to int
    if input_type == "camera":
        try:
            source = int(source)
        except (TypeError, ValueError):
            pass

    # ── Override confidence threshold ─────────────────────────────────────
    if args.confidence is not None:
        config.setdefault("detection", {})["confidence_threshold"] = args.confidence

    # ── Instantiate model ─────────────────────────────────────────────────
    print(f"\n⏳ Loading model '{model_name}' …")
    model = get_model(model_name, config)
    print(f"✅ Model '{model_name}' ready.\n")

    # ── Optional detection logger ─────────────────────────────────────────
    det_logger = None
    if args.log:
        ts = time.strftime("%Y%m%d_%H%M%S")
        log_path = ROOT_DIR / "logs" / f"detections_{model_name}_{ts}.csv"
        det_logger = DetectionLogger(log_path)
        logger.info("Logging detections to %s", log_path)

    # ── Run pipeline ──────────────────────────────────────────────────────
    from app.pipeline import RealtimePipeline

    try:
        pipeline = RealtimePipeline(model, config, det_logger=det_logger)
        pipeline.run(input_type=input_type, source=source)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        if det_logger:
            det_logger.close()
            logger.info("Detection log saved")

    logger.info("Done.")


if __name__ == "__main__":
    main()
