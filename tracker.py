#!/usr/bin/env python3
"""Detect two neck markers and produce a warped, fixed-size fretboard crop."""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from config import (
    CALIBRATION_PATH,
    CROP_SIZE,
    CLASSES,
    DATA_DIR,
    load_marker_calibration,
)


class MarkerTracker:
    def __init__(self, ranges, hold_frames=8, alpha=0.35, min_area=80):
        self.ranges = ranges
        self.hold_frames = hold_frames
        self.alpha = alpha
        self.min_area = min_area
        self.positions = [None, None]
        self.lost_frames = [0, 0]

    def detect_marker(self, hsv, marker_index):
        marker_range = self.ranges[marker_index]
        lower = np.array(marker_range["lower"], dtype=np.uint8)
        upper = np.array(marker_range["upper"], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < self.min_area:
            return None
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            return None
        return (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )

    def update(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        measured = [
            self.detect_marker(hsv, 0),
            self.detect_marker(hsv, 1),
        ]
        for index, position in enumerate(measured):
            if position is None:
                self.lost_frames[index] += 1
                continue
            self.lost_frames[index] = 0
            position = np.array(position, dtype=np.float32)
            if self.positions[index] is None:
                self.positions[index] = position
            else:
                self.positions[index] = (
                    self.alpha * position
                    + (1.0 - self.alpha) * self.positions[index]
                )
        return [
            None if lost > self.hold_frames else position
            for lost, position in zip(self.lost_frames, self.positions)
        ]


def crop_fretboard(frame, position0, position1, output_size=CROP_SIZE):
    if position0 is None or position1 is None:
        return None
    point0 = np.float32(position0)
    point1 = np.float32(position1)
    neck = point1 - point0
    length = float(np.linalg.norm(neck))
    if length < 20:
        return None

    direction = neck / length
    perpendicular = np.float32([-direction[1], direction[0]])
    # Include neck strings and a small margin around the two marker points.
    half_width = max(length * 0.18, 30.0)
    source = np.float32(
        [
            point0 - perpendicular * half_width,
            point1 - perpendicular * half_width,
            point1 + perpendicular * half_width,
            point0 + perpendicular * half_width,
        ]
    )
    destination = np.float32(
        [
            [0, 0],
            [output_size[0] - 1, 0],
            [output_size[0] - 1, output_size[1] - 1],
            [0, output_size[1] - 1],
        ]
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    crop = cv2.warpPerspective(frame, transform, output_size)
    return crop


def hsv_range_around(pixel_hsv, h_window=12, s_window=55, v_window=55):
    h, s, v = map(int, pixel_hsv)
    h_low = max(0, h - h_window)
    h_high = min(179, h + h_window)
    s_low = max(45, s - s_window)
    s_high = min(255, s + s_window)
    v_low = max(45, v - v_window)
    v_high = min(255, v + v_window)
    return [h_low, s_low, v_low], [h_high, s_high, v_high]


def save_calibration(markers):
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"markers": markers}
    CALIBRATION_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved HSV calibration to {CALIBRATION_PATH}")


def click_callback(event, x, y, flags, parameter):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    state = parameter
    hsv_frame = cv2.cvtColor(state["frame"], cv2.COLOR_BGR2HSV)
    lower, upper = hsv_range_around(hsv_frame[y, x])
    marker_index = state["marker_index"]
    state["ranges"][marker_index] = {
        "name": f"marker_{marker_index}",
        "lower": lower,
        "upper": upper,
    }
    print(
        f"marker {marker_index}: lower={lower}, upper={upper}"
    )
    save_calibration(state["ranges"])


def random_dataset_image():
    paths = [
        path
        for class_name in CLASSES
        for path in (DATA_DIR / "train" / class_name).glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return cv2.imread(str(random.choice(paths))) if paths else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--hold", type=int, default=8)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    ranges = [dict(marker) for marker in load_marker_calibration()]
    tracker = MarkerTracker(ranges, hold_frames=args.hold)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        print(
            "Could not open webcam. Enable camera access for Terminal/Cursor under "
            "System Settings > Privacy & Security > Camera."
        )
        return

    window = "Fretboard Tracker"
    cv2.namedWindow(window)
    state = {"frame": None, "marker_index": 0, "ranges": ranges}
    cv2.setMouseCallback(window, click_callback, state)
    print("Press 0 or 1 to choose the sticker to calibrate.")
    print("Click a sticker pixel after choosing its marker number.")
    print("Press 2 to calibrate both? No: press ESC to quit.")

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            print(
                "Could not read camera frame. Enable camera access for Terminal/Cursor "
                "under System Settings > Privacy & Security > Camera."
            )
            break
        frame = cv2.flip(frame, 1)
        state["frame"] = frame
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
                    0.8,
                    (0, 255, 0),
                    2,
                )

        crop = crop_fretboard(display, positions[0], positions[1])
        if crop is not None:
            cv2.imshow("Fretboard Crop", crop)
        if args.compare:
            dataset_frame = random_dataset_image()
            if dataset_frame is not None:
                dataset_frame = cv2.resize(dataset_frame, (frame.shape[1], frame.shape[0]))
                if crop is not None:
                    live_panel = cv2.resize(crop, (320, 320))
                    dataset_panel = cv2.resize(dataset_frame, (320, 320))
                    cv2.imshow(
                        "Compare: live crop | random dataset",
                        np.hstack([live_panel, dataset_panel]),
                    )

        cv2.putText(
            display,
            f"Calibrating marker {state['marker_index']}" if args.calibrate else "Tracker",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if ord("0") <= key <= ord("1"):
            state["marker_index"] = key - ord("0")
            args.calibrate = True

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
