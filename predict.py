#!/usr/bin/env python3
"""Live webcam chord prediction using tracked fretboard crops."""

import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import models, transforms

from config import (
    CROP_SIZE,
    PREDICT_EVERY,
    CLASSES,
    MODEL_PATH,
    get_device,
)
from tracker import MarkerTracker, crop_fretboard, load_marker_calibration
from train import Letterbox


def open_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        print(
            "Could not open webcam. Enable camera access for Terminal/Cursor under "
            "System Settings > Privacy & Security > Camera."
        )
    return camera


def load_model(model_path, device):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run python train.py first."
        )
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    classes = tuple(checkpoint["classes"])
    if classes != tuple(CLASSES):
        raise ValueError(
            f"Checkpoint classes {classes} do not match configured classes {tuple(CLASSES)}"
        )
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, classes


def preprocess(crop, device):
    frame = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_frame = Image.fromarray(frame)
    transform = transforms.Compose(
        [
            Letterbox(CROP_SIZE[0]),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    tensor = transform(pil_frame)
    tensor = tensor.unsqueeze(0).to(device)
    return tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    device = get_device()
    model, classes = load_model(args.model, device)
    ranges = [dict(marker) for marker in load_marker_calibration()]
    tracker = MarkerTracker(ranges)

    camera = open_camera(args.camera)
    if not camera.isOpened():
        return

    cv2.namedWindow("Chord Predictor")
    prediction_history = deque(maxlen=5)
    prediction_text_history = deque(maxlen=3)
    frame_count = 0
    last_name = "no chord"
    last_confidence = 0.0
    last_prediction = "no chord"
    start_time = time.monotonic()
    fps_frame_count = 0
    fps = 0.0

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            print(
                "Could not read camera frame. Enable camera access for Terminal/Cursor "
                "under System Settings > Privacy & Security > Camera."
            )
            break
        frame = cv2.flip(frame, 1)
        frame_count += 1
        fps_frame_count += 1
        positions = tracker.update(frame)
        display = frame.copy()
        for index, position in enumerate(positions):
            if position is not None:
                cv2.circle(
                    display,
                    (int(position[0]), int(position[1]),
                    ),
                    7,
                    (0, 255, 0),
                    -1,
                )
                cv2.putText(
                    display,
                    str(index),
                    (int(position[0]) + 10, int(position[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

        crop = crop_fretboard(frame, positions[0], positions[1])
        if crop is not None:
            cv2.imshow("Crop preview", cv2.resize(crop, (224, 224)))

        if frame_count % PREDICT_EVERY == 0 and crop is not None:
            try:
                with torch.no_grad():
                    probabilities = torch.softmax(
                        model(preprocess(crop, device)), dim=1
                    ).cpu()[0]
                raw_index = int(probabilities.argmax().item())
                confidence = float(probabilities[raw_index].item())
                raw_name = classes[raw_index]
                prediction_history.append((raw_name, confidence))

                counts = Counter(name for name, _ in prediction_history)
                majority_name = max(counts, key=counts.get)
                matching = [
                    confidence
                    for name, confidence in prediction_history
                    if name == majority_name
                ]
                majority_confidence = sum(matching) / len(matching)

                if majority_confidence < 0.50:
                    last_name = "no chord"
                    last_confidence = majority_confidence
                elif majority_confidence > 0.70:
                    last_name = majority_name
                    last_confidence = majority_confidence

                last_prediction = last_name
                prediction_text = (
                    "no chord"
                    if last_name == "no chord"
                    else f"{last_name}"
                )
                print(
                    f"→ {prediction_text:<4} confidence: {last_confidence:.0%}"
                )
                prediction_text_history.append(
                    f"{prediction_text} {last_confidence:.0%}"
                )
            except RuntimeError as error:
                print(f"Prediction failed: {error}")

        elapsed = time.monotonic() - start_time
        if elapsed >= 1.0:
            fps = fps_frame_count / elapsed
            fps_frame_count = 0
            start_time = time.monotonic()

        cv2.putText(
            display,
            last_name,
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            f"confidence: {last_confidence:.0%}",
            (20, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        visible = sum(position is not None for position in positions)
        hud = (
            f"FPS: {fps:.1f} | markers visible/lost: {visible}/"
            f"{2-visible} | frame: {frame_count}"
        )
        cv2.putText(
            display,
            hud,
            (20, display.shape[0] - 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        history_text = " | ".join(list(prediction_text_history))
        cv2.putText(
            display,
            history_text,
            (20, display.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("Chord Predictor", display)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
