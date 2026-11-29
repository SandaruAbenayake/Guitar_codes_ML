#!/usr/bin/env python3
"""Capture live tracked fretboard crops into a class folder."""

import argparse
import time
from pathlib import Path

import cv2

from config import CLASSES
from tracker import MarkerTracker, crop_fretboard, load_marker_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chord", required=True, choices=CLASSES)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data_own")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be at least 1")

    output_dir = args.output / args.chord
    output_dir.mkdir(parents=True, exist_ok=True)
    ranges = [dict(marker) for marker in load_marker_calibration()]
    tracker = MarkerTracker(ranges)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        print(
            "Could not open webcam. Enable camera access for Terminal/Cursor under "
            "System Settings > Privacy & Security > Camera."
        )
        return

    cv2.namedWindow("Collect Own Chord Data")
    recording = False
    frame_count = 0
    saved_count = 0
    print(f"Collecting {args.chord}; press SPACE to start/stop, ESC to quit.")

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
        positions = tracker.update(frame)
        crop = crop_fretboard(frame, positions[0], positions[1])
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

        if recording and crop is not None and frame_count % args.every == 0:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            destination = output_dir / f"{args.chord}_{timestamp}_{saved_count:05d}.jpg"
            cv2.imwrite(str(destination), crop)
            saved_count += 1

        state = "RECORDING" if recording else "PAUSED"
        color = (0, 0, 255) if recording else (0, 255, 255)
        cv2.putText(
            display,
            f"{state} | chord: {args.chord} | saved: {saved_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
        )
        cv2.imshow("Collect Own Chord Data", display)
        if crop is not None:
            cv2.imshow("Own Crop", cv2.resize(crop, (224, 224)))
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            recording = not recording
            print("Recording started." if recording else "Recording paused.")
        elif key == 27:
            break

    camera.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved_count} images to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
