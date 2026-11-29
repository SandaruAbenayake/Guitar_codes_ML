from pathlib import Path
import json

CLASSES = ("C", "D", "Em", "F", "G")
IMAGE_SIZE = 224
PREDICT_EVERY = 5

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = PROJECT_DIR / "models" / "chord_model.pt"
CALIBRATION_PATH = PROJECT_DIR / "config" / "marker_calibration.json"
CROP_SIZE = (224, 224)

# Conservative defaults; click-calibrate or edit these for your colored stickers.
MARKER_HSV_RANGES = (
    {"name": "marker_0", "lower": [100, 80, 70], "upper": [140, 255, 255]},
    {"name": "marker_1", "lower": [0, 100, 70], "upper": [12, 255, 255]},
)

def load_marker_calibration():
    if not CALIBRATION_PATH.is_file():
        return MARKER_HSV_RANGES
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        return tuple(data["markers"])
    except (KeyError, json.JSONDecodeError, OSError):
        print(f"Could not read {CALIBRATION_PATH}; using default HSV ranges.")
        return MARKER_HSV_RANGES


def get_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
