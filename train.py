#!/usr/bin/env python3
"""Train a two-phase MobileNetV2 chord classifier."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim import Adam
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from tqdm import tqdm

from config import CLASSES, DATA_DIR, IMAGE_SIZE, MODEL_PATH, get_device


class Letterbox:
    """Resize without geometric distortion and pad the remaining area."""

    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        image = image.convert("RGB")
        image.thumbnail((self.size, self.size), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), (128, 128, 128))
        left = (self.size - image.width) // 2
        top = (self.size - image.height) // 2
        canvas.paste(image, (left, top))
        return canvas


def build_transforms(training):
    operations = [Letterbox(IMAGE_SIZE)]
    if training:
        operations.extend(
            [
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03
                ),
                transforms.RandomRotation(5),
                transforms.RandomAffine(
                    degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                    p=0.2,
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return transforms.Compose(operations)


def build_model(num_classes, pretrained):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def set_trainable_phase(model, phase):
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if phase == 2:
        for block in model.features[-5:]:
            for parameter in block.parameters():
                parameter.requires_grad = True


def run_epoch(model, loader, criterion, device, optimizer=None, label="train"):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    progress = tqdm(loader, desc=label, leave=False)
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size
            progress.set_postfix(
                loss=f"{total_loss / total_examples:.4f}",
                acc=f"{total_correct / total_examples:.3f}",
            )
    return total_loss / total_examples, total_correct / total_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--phase1-epochs", type=int, default=3)
    parser.add_argument("--phase2-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-lr", type=float, default=1e-4)
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Load chord_model.pt and add oversampled data_own crops.",
    )
    parser.add_argument("--own-dir", type=Path, default=Path(__file__).parent / "data_own")
    parser.add_argument("--own-repeat", type=int, default=5)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip ImageNet weights (useful only for offline/testing runs).",
    )
    args = parser.parse_args()

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    train_data = datasets.ImageFolder(train_dir, transform=build_transforms(True))
    val_data = datasets.ImageFolder(val_dir, transform=build_transforms(False))
    if train_data.classes != list(CLASSES) or val_data.classes != list(CLASSES):
        raise ValueError(
            f"Expected classes {list(CLASSES)}, got train={train_data.classes}, "
            f"val={val_data.classes}"
        )

    sampler = None
    if args.finetune:
        if not args.model_path.is_file():
            raise FileNotFoundError(
                f"--finetune requires an existing checkpoint: {args.model_path}"
            )
        own_data = datasets.ImageFolder(args.own_dir, transform=build_transforms(True))
        if not own_data.samples:
            raise ValueError(f"No own-data images found under {args.own_dir}")
        if own_data.classes != list(CLASSES):
            raise ValueError(
                f"Own-data classes must match {list(CLASSES)}, got {own_data.classes}"
            )

        public_data = train_data
        train_data = ConcatDataset([public_data, own_data])
        public_length = len(public_data)
        own_length = len(own_data)
        weights = [
            1.0
        ] * public_length + [float(args.own_repeat)] * own_length
        sampler = WeightedRandomSampler(
            weights,
            num_samples=public_length + args.own_repeat * own_length,
            replacement=True,
        )
        print(
            f"Fine-tuning: public train + own data oversampled {args.own_repeat}x "
            f"(own-repeat={args.own_repeat})."
        )

    device = get_device()
    print(f"Device: {device}")
    if args.finetune:
        public_counts = Counter(label for _, label in public_data.samples)
        own_counts = Counter(label for _, label in own_data.samples)
        train_counts = Counter()
        for index in range(len(CLASSES)):
            train_counts[index] = (
                public_counts[index]
                + args.own_repeat * own_counts[index]
            )
    else:
        train_counts = Counter(label for _, label in train_data.samples)
    count_values = [train_counts[index] for index in range(len(CLASSES))]
    ratio = max(count_values) / min(count_values)
    class_weights = None
    if ratio >= 1.25:
        if args.finetune:
            weighted_labels = [
                label
                for _, label in public_data.samples
            ]
            weighted_labels.extend(
                label
                for _, label in own_data.samples
                for _ in range(args.own_repeat)
            )
        else:
            weighted_labels = [label for _, label in train_data.samples]
        weights = compute_class_weight(
            class_weight="balanced",
            classes=list(range(len(CLASSES))),
            y=weighted_labels,
        )
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"Using balanced class weights (max/min class count ratio: {ratio:.2f}).")
    else:
        print(f"Class counts are sufficiently balanced (max/min ratio: {ratio:.2f}).")
    print(
        "Letterbox preprocessing keeps each fretboard crop's aspect ratio and pads "
        "to 224×224; this avoids distorting chord/fret geometry."
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    model = build_model(len(CLASSES), pretrained=not args.no_pretrained).to(device)
    if args.finetune:
        checkpoint = torch.load(
            args.model_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded existing checkpoint: {args.model_path}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    total_epochs = args.phase1_epochs + args.phase2_epochs

    for phase, epochs, learning_rate in (
        (1, args.phase1_epochs, args.phase1_lr),
        (2, args.phase2_epochs, args.phase2_lr),
    ):
        set_trainable_phase(model, phase)
        optimizer = Adam(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )
        print(
            f"Phase {phase}: {'frozen backbone' if phase == 1 else 'last 5 backbone blocks unfrozen'}, "
            f"{epochs} epochs, lr={learning_rate:g}"
        )
        for phase_epoch in range(1, epochs + 1):
            epoch = (args.phase1_epochs if phase == 2 else 0) + phase_epoch
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, device, optimizer, "train"
            )
            val_loss, val_accuracy = run_epoch(
                model, val_loader, criterion, device, label="val"
            )
            print(
                f"Epoch {epoch:02d}/{total_epochs} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.3f} | "
                f"val loss {val_loss:.4f}, acc {val_accuracy:.3f}"
            )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                torch.save(
                    {
                        "model_state_dict": best_state,
                        "classes": list(CLASSES),
                        "image_size": IMAGE_SIZE,
                        "architecture": "mobilenet_v2",
                        "best_val_loss": best_loss,
                    },
                    args.model_path,
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} epochs without val-loss improvement.")
                break
        if epochs_without_improvement >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training completed without producing a best checkpoint.")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Saved best checkpoint and class names to {args.model_path.resolve()}")


if __name__ == "__main__":
    main()
