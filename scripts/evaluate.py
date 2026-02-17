"""
scripts.evaluate — Evaluate a trained waste-sorter model.

Usage::

    python -m scripts.evaluate
    python -m scripts.evaluate --model vgg16

"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.utils import ROOT_DIR, load_config, setup_logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evaluate",
        description="Evaluate a trained waste-sorter model on the test set.",
    )
    parser.add_argument("--model", "-m", help="Model name (overrides config)")
    parser.add_argument("--config", "-c",
                        default=str(ROOT_DIR / "configs" / "config.yaml"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    logger = setup_logging(config)

    model_name = args.model or config.get("model", "vgg16")

    logger.info("=" * 60)
    logger.info("Evaluation — model=%s", model_name)
    logger.info("=" * 60)

    from models import get_model
    model = get_model(model_name, config)

    test_dir = ROOT_DIR / config.get("dataset", {}).get("test_dir", "Resources/Dataset/Test")
    if not test_dir.exists():
        logger.error("Test directory not found: %s", test_dir)
        sys.exit(1)

    metrics = model.evaluate(test_dir, config=config)

    # Pretty-print results
    print("\n" + "=" * 50)
    print(f"  Evaluation Results — {model_name}")
    print("=" * 50)

    report = metrics.pop("classification_report", None)
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    if report:
        print("\n  Classification Report:")
        print(f"  {'Class':15s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>10s}")
        print("  " + "-" * 55)
        for cls_name in ["Organic", "Recyclable"]:
            r = report.get(cls_name, {})
            print(
                f"  {cls_name:15s} {r.get('precision', 0):10.4f} "
                f"{r.get('recall', 0):10.4f} {r.get('f1-score', 0):10.4f} "
                f"{r.get('support', 0):10.0f}"
            )
        acc = report.get("accuracy", 0)
        print(f"\n  {'Accuracy':15s} {acc:10.4f}")
    print()

    # Save to JSON
    log_dir = ROOT_DIR / config.get("logging", {}).get("csv_path", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = log_dir / f"eval_{model_name}_{ts}.json"

    # Re-add report for JSON serialisation
    if report:
        metrics["classification_report"] = report
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
