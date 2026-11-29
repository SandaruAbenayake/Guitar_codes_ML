#!/usr/bin/env python3
"""Evaluate a trained chord model on the independent test split."""

import argparse
import csv
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from config import CLASSES, DATA_DIR, IMAGE_SIZE, MODEL_PATH, OUTPUTS_DIR, get_device
from train import Letterbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument(
        "--split", choices=("test", "val"), default="test",
        help="Use the independent source-nested test set, or supplied validation set.",
    )
    args = parser.parse_args()
    data = datasets.ImageFolder(
        args.data_dir / args.split,
        transform=transforms.Compose(
            [
                Letterbox(IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        ),
    )
    if data.classes != list(CLASSES):
        raise ValueError(f"Expected classes {list(CLASSES)}, got {data.classes}")
    if not args.model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {args.model_path}")

    device = get_device()
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=True)
    if checkpoint.get("classes") != list(CLASSES):
        raise ValueError("Checkpoint classes do not match the configured class order.")
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    loader = DataLoader(data, batch_size=32, shuffle=False, num_workers=0)

    actual = []
    predicted = []
    confidences = []
    with torch.no_grad():
        for images, labels in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
            batch_predictions = probabilities.argmax(axis=1)
            actual.extend(labels.numpy().tolist())
            predicted.extend(batch_predictions.tolist())
            confidences.extend(probabilities.max(axis=1).tolist())

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    errors_dir = args.outputs_dir / "errors"
    errors_dir.mkdir(parents=True, exist_ok=True)
    generated_error = re.compile(r"^\d{2}_true-.+_pred-.+_conf-\d+\.\d{3}_.+$")
    for existing in errors_dir.iterdir():
        if existing.is_file() and (
            generated_error.match(existing.name)
            or existing.name == f"top_confident_errors_{args.split}.csv"
        ):
            existing.unlink()
    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASSES)))
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted chord",
        ylabel="True chord",
        title=f"Confusion matrix — {args.split} split",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    matrix_path = args.outputs_dir / f"confusion_matrix_{args.split}.png"
    figure.savefig(matrix_path, dpi=160)
    plt.close(figure)

    report = classification_report(
        actual,
        predicted,
        labels=range(len(CLASSES)),
        target_names=CLASSES,
        zero_division=0,
    )
    report_path = args.outputs_dir / f"classification_report_{args.split}.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"Evaluation split: {args.split} ({len(actual)} images)")
    print(report)
    print(f"Classification report saved to {report_path.resolve()}")
    print(f"Confusion matrix saved to {matrix_path.resolve()}")

    wrong = [
        (index, confidences[index])
        for index in range(len(actual))
        if actual[index] != predicted[index]
    ]
    wrong.sort(key=lambda item: item[1], reverse=True)
    top_wrong = wrong[:10]
    index_to_path = [path for path, _ in data.samples]
    csv_path = errors_dir / f"top_confident_errors_{args.split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["rank", "image", "true_class", "predicted_class", "confidence"])
        for rank, (index, confidence) in enumerate(top_wrong, start=1):
            source = index_to_path[index]
            true_name = CLASSES[actual[index]]
            predicted_name = CLASSES[predicted[index]]
            image_path = errors_dir / (
                f"{rank:02d}_true-{true_name}_pred-{predicted_name}_"
                f"conf-{confidence:.3f}_{Path(source).name}"
            )
            shutil.copy2(source, image_path)
            print(
                f"{rank:2d}. {Path(source).name}: true={true_name}, "
                f"predicted={predicted_name}, confidence={confidence:.1%}"
            )
            writer.writerow(
                [rank, image_path.name, true_name, predicted_name, f"{confidence:.6f}"]
            )
    print(f"Saved {len(top_wrong)} confidently wrong images and report to {errors_dir.resolve()}")
    if not top_wrong:
        print("No incorrect predictions; the errors directory has no images.")


if __name__ == "__main__":
    main()
