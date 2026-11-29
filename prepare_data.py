#!/usr/bin/env python3
"""Inspect the source dataset and copy its supplied splits into the project."""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

from config import CLASSES, DATA_DIR, OUTPUTS_DIR

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ANNOTATION_SUFFIXES = {".txt", ".json", ".csv", ".xml"}
SEED = 42


def image_files(directory):
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def inspect_source(source):
    train_root = source / "training_data" / "train"
    val_root = source / "training_data" / "val"
    test_root = source / "test_data"
    for path in (train_root, val_root, test_root):
        if not path.is_dir():
            raise FileNotFoundError(f"Expected dataset directory not found: {path}")

    split_files = {
        "train": {name: image_files(train_root / name) for name in CLASSES},
        "val": {name: image_files(val_root / name) for name in CLASSES},
        "test": {name: [] for name in CLASSES},
    }
    for class_dir in test_root.rglob("*"):
        if class_dir.is_dir() and class_dir.name in CLASSES:
            split_files["test"][class_dir.name].extend(image_files(class_dir))
    for split in split_files:
        for name in CLASSES:
            split_files[split][name] = sorted(set(split_files[split][name]))
            if not split_files[split][name]:
                raise ValueError(f"No {name} images found in the {split} split.")

    all_files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    )
    extensions = Counter(p.suffix.lower() or "[no extension]" for p in all_files)
    annotations = [p for p in all_files if p.suffix.lower() in ANNOTATION_SUFFIXES]
    sizes = []
    corrupt = []
    for split in split_files.values():
        for paths in split.values():
            for path in paths:
                try:
                    with Image.open(path) as image:
                        sizes.append(image.size)
                except (OSError, UnidentifiedImageError):
                    corrupt.append(path)
    if corrupt:
        raise ValueError(f"Unreadable images found: {corrupt[:5]}")

    widths = [width for width, _ in sizes]
    heights = [height for _, height in sizes]
    print(f"Dataset source: {source.resolve()}")
    print("Layout: class folders in training_data/{train,val}; test_data/{source}/{class}")
    print(f"File types: {dict(sorted(extensions.items()))}")
    print(f"Annotation files (YOLO/COCO/CSV/XML): {len(annotations)}")
    if annotations:
        for path in annotations[:20]:
            print(f"  {path.relative_to(source)}")
    print("Image counts:")
    for split, class_map in split_files.items():
        print(f"  {split}: " + ", ".join(f"{name}={len(class_map[name])}" for name in CLASSES))
    print(
        "Image dimensions (pixels): "
        f"width min/max/mean={min(widths)}/{max(widths)}/{sum(widths) / len(widths):.1f}; "
        f"height min/max/mean={min(heights)}/{max(heights)}/{sum(heights) / len(heights):.1f}"
    )
    print(f"Total readable images: {len(sizes)}")
    return split_files


def make_sample_grids(split_files, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for name in CLASSES:
        paths = [
            path
            for split in split_files.values()
            for path in split[name]
        ]
        rng.shuffle(paths)
        paths = paths[:25]
        figure, axes = plt.subplots(5, 5, figsize=(12, 9))
        figure.suptitle(f"{name} — deterministic 5×5 sample")
        for axis, path in zip(axes.flat, paths):
            with Image.open(path) as image:
                axis.imshow(image.convert("RGB"))
            axis.axis("off")
        for axis in list(axes.flat)[len(paths):]:
            axis.axis("off")
        figure.tight_layout()
        destination = output_dir / f"samples_{name}.png"
        figure.savefig(destination, dpi=120)
        plt.close(figure)
        print(f"Saved sample grid: {destination}")


def copy_splits(split_files, destination, source):
    for split, class_map in split_files.items():
        for name, paths in class_map.items():
            target_dir = destination / split / name
            target_dir.mkdir(parents=True, exist_ok=True)
            for existing in image_files(target_dir):
                existing.unlink()
            for path in paths:
                if split == "test":
                    source_name = path.relative_to(source / "test_data").parts[0]
                    filename = f"{source_name}_{path.name}"
                else:
                    filename = path.name
                shutil.copy2(path, target_dir / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "archive",
        help="Dataset root containing training_data/ and test_data/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Destination for normalized train/val/test class folders.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory for class sample grids.",
    )
    args = parser.parse_args()
    split_files = inspect_source(args.source)
    make_sample_grids(split_files, args.outputs_dir)
    copy_splits(split_files, args.data_dir, args.source)
    print(f"Prepared data under {args.data_dir.resolve()} (supplied split membership preserved).")


if __name__ == "__main__":
    main()
