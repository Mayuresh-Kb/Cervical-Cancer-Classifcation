"""Create final, out-of-fold confusion matrices from cross-validation predictions.

Each row in an ``oof_predictions.csv`` file was predicted by a fold that did
not train on that image's source group. These matrices are therefore suitable
for final reporting, unlike training-set diagnostic matrices.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


CLASS_ORDER = (
    "im_Dyskeratotic",
    "im_Koilocytotic",
    "im_Metaplastic",
    "im_Parabasal",
    "im_Superficial-Intermediate",
)

MODEL_TITLES = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "densenet121": "DenseNet-121",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet-18",
}


def model_name(run_dir: Path) -> str:
    """Extract model name from directories such as densenet121_20261008T182428Z."""
    return re.sub(r"_\d{8}T\d{6}Z$", "", run_dir.name)


def read_predictions(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path} is empty")
    return [row["true_class"] for row in rows], [row["predicted_class"] for row in rows]


def write_matrix(y_true: list[str], y_pred: list[str], name: str, output: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    figure, axis = plt.subplots(figsize=(8.0, 6.6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        title=f"Out-of-fold confusion matrix: {MODEL_TITLES.get(name, name)}",
        xlabel="Predicted class",
        ylabel="True class",
        xticks=np.arange(len(CLASS_ORDER)),
        yticks=np.arange(len(CLASS_ORDER)),
        xticklabels=[label.replace("im_", "") for label in CLASS_ORDER],
        yticklabels=[label.replace("im_", "") for label in CLASS_ORDER],
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > threshold else "black")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Image count")
    figure.tight_layout()
    figure.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot final confusion matrices from CV out-of-fold predictions.")
    parser.add_argument("--runs-dir", type=Path, default=Path("cv_runs"), help="Directory containing model CV run folders.")
    parser.add_argument("--output-dir", type=Path, default=Path("paper_figures/oof_confusion_matrices"), help="Destination for PNG figures.")
    parser.add_argument(
        "--oof",
        action="append",
        metavar="MODEL=CSV_PATH",
        help="Explicit input. Repeat once per model; for example densenet121=Downloads/oof_predictions.csv.",
    )
    args = parser.parse_args()

    if args.oof:
        files = []
        for item in args.oof:
            if "=" not in item:
                raise ValueError(f"Expected MODEL=CSV_PATH, received: {item}")
            name, raw_path = item.split("=", 1)
            path = Path(raw_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append((name, path))
    else:
        discovered = sorted(args.runs_dir.glob("*/oof_predictions.csv"))
        if not discovered:
            raise FileNotFoundError(f"No oof_predictions.csv files found beneath {args.runs_dir}")
        files = [(model_name(path.parent), path) for path in discovered]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, file in files:
        y_true, y_pred = read_predictions(file)
        output = args.output_dir / f"{name}_oof_confusion_matrix.png"
        write_matrix(y_true, y_pred, name, output)
        print(f"Saved {output} ({len(y_true)} out-of-fold predictions)")


if __name__ == "__main__":
    main()
