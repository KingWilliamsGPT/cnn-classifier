"""
scripts.train — Train a waste-sorter model from the command line.

Usage::

    # Use config.yaml defaults
    python -m scripts.train

    # Override model / hyperparameters
    python -m scripts.train --model vgg16 --epochs 30 --batch-size 64

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Bootstrap project root
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.utils import ROOT_DIR, load_config, setup_logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="train",
        description="Train a waste-sorter model.",
    )
    parser.add_argument("--model", "-m", help="Model name (overrides config)")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--config", "-c",
                        default=str(ROOT_DIR / "configs" / "config.yaml"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    logger = setup_logging(config)

    # Apply CLI overrides
    model_name = args.model or config.get("model", "vgg16")
    if args.epochs:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr:
        config.setdefault("training", {})["learning_rate"] = args.lr

    logger.info("=" * 60)
    logger.info("Training — model=%s", model_name)
    logger.info("=" * 60)

    from models import get_model
    model = get_model(model_name, config)

    train_dir = ROOT_DIR / config.get("dataset", {}).get("train_dir", "Resources/Dataset/Train")
    if not train_dir.exists():
        logger.error("Training directory not found: %s", train_dir)
        sys.exit(1)

    history = model.train(train_dir, config=config)
    logger.info("Training finished.")


if __name__ == "__main__":
    main()
