"""Plot confidence-threshold curves from cross-validation out-of-fold predictions.

For each threshold t, a prediction is retained when its maximum softmax
probability is at least t. Precision is correctness among retained predictions,
recall is correct retained predictions divided by all out-of-fold samples, and
F1 is their harmonic mean. The curves therefore describe selective
classification behaviour rather than object-detection confidence metrics.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODEL_TITLES = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "densenet121": "DenseNet-121",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet-18",
}
MODEL_ORDER = ("densenet121", "efficientnet_b0", "resnet18", "convnext_tiny")


def read_rows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path} is empty")
    confidence = np.asarray([float(row["confidence"]) for row in rows])
    correct = np.asarray([row["true_class"] == row["predicted_class"] for row in rows])
    return confidence, correct


def curves(confidence: np.ndarray, correct: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    precision, recall, f1 = [], [], []
    total = len(correct)
    for threshold in thresholds:
        retained = confidence >= threshold
        retained_count = int(retained.sum())
        true_positive = int((correct & retained).sum())
        p = true_positive / retained_count if retained_count else 1.0
        r = true_positive / total
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return np.asarray(precision), np.asarray(recall), np.asarray(f1)


def parse_inputs(items: list[str]) -> dict[str, Path]:
    parsed = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected MODEL=CSV_PATH, received: {item}")
        name, raw_path = item.split("=", 1)
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        parsed[name] = path
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot confidence-threshold curves from out-of-fold predictions.")
    parser.add_argument("--oof", action="append", required=True, metavar="MODEL=CSV_PATH", help="Repeat once per model.")
    parser.add_argument("--output", type=Path, default=Path("paper_figures/oof_confidence_curves.png"))
    parser.add_argument("--metric", choices=("all", "f1"), default="all", help="Plot all three curves or only F1-score.")
    args = parser.parse_args()
    inputs = parse_inputs(args.oof)
    thresholds = np.linspace(0.0, 1.0, 201)
    panels = (("Precision", 0), ("Recall", 1), ("F1-score", 2)) if args.metric == "all" else (("F1-score", 2),)
    figure, axes_array = plt.subplots(1, len(panels), figsize=(14.6, 4.25) if args.metric == "all" else (6.3, 4.7), sharex=True)
    axes = np.atleast_1d(axes_array)
    for name in MODEL_ORDER:
        if name not in inputs:
            continue
        confidence, correct = read_rows(inputs[name])
        metric_curves = curves(confidence, correct, thresholds)
        for axis, (_, index) in zip(axes, panels):
            axis.plot(thresholds, metric_curves[index], linewidth=2, label=MODEL_TITLES.get(name, name))
    for axis, (title, _) in zip(axes, panels):
        axis.set_title(f"{title}-confidence", fontsize=12, fontweight="bold")
        axis.set_xlabel("Confidence threshold")
        axis.set_ylabel(title)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
    axes[0].legend(loc="lower left", frameon=True, fontsize=8.5)
    title = "Out-of-fold selective-classification confidence curves" if args.metric == "all" else "Out-of-fold F1-score confidence curve"
    figure.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
