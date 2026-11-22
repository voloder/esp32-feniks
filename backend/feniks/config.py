"""Settings. Every value can be overridden with an environment variable."""

import os
from pathlib import Path


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FENIKS_DATA_DIR", BACKEND_DIR / "data"))
CAMERAS_FILE = Path(os.environ.get("FENIKS_CAMERAS_FILE", BACKEND_DIR / "cameras.json"))

HOST = os.environ.get("FENIKS_HOST", "0.0.0.0")
PORT = _int("FENIKS_PORT", 8000)

# ---- Model ----
# Pretrained YOLOv8n fire & smoke detector (D-Fire dataset), downloaded
# from Hugging Face on first start. Set FENIKS_MODEL_PATH to use a local
# .pt file instead (any Ultralytics model with "fire"/"flame"/"smoke" classes).
MODEL_REPO = os.environ.get("FENIKS_MODEL_REPO", "rabahdev/fire-smoke-yolov8n")
MODEL_FILE = os.environ.get("FENIKS_MODEL_FILE", "best.pt")
MODEL_PATH = os.environ.get("FENIKS_MODEL_PATH", "")
IMAGE_SIZE = _int("FENIKS_IMAGE_SIZE", 640)

# Minimum confidence for a single detection to count.
FIRE_CONFIDENCE = _float("FENIKS_FIRE_CONFIDENCE", 0.35)
SMOKE_CONFIDENCE = _float("FENIKS_SMOKE_CONFIDENCE", 0.30)

# ---- Lighting ----
NIGHT_BRIGHTNESS = _float("FENIKS_NIGHT_BRIGHTNESS", 45)   # mean luminance below = night
DUSK_BRIGHTNESS = _float("FENIKS_DUSK_BRIGHTNESS", 85)     # below = dusk / dim
NIGHT_GLOW = os.environ.get("FENIKS_NIGHT_GLOW", "1") == "1"
GLOW_MIN_AREA = _float("FENIKS_GLOW_MIN_AREA", 0.0004)     # fraction of the image

# ---- Alerts ----
# An alert is raised when something is detected in CONFIRM_FRAMES of the
# last WINDOW_FRAMES photos (filters out one-off false detections).
WINDOW_FRAMES = _int("FENIKS_WINDOW_FRAMES", 5)
CONFIRM_FRAMES = _int("FENIKS_CONFIRM_FRAMES", 3)
# An active alert ends after this many seconds without detections.
CLEAR_SECONDS = _int("FENIKS_CLEAR_SECONDS", 30)
# After an operator marks a false alarm, ignore that camera for this long.
FALSE_ALARM_SNOOZE_SECONDS = _int("FENIKS_FALSE_ALARM_SNOOZE", 120)

# ---- Cameras ----
OFFLINE_AFTER_SECONDS = _int("FENIKS_OFFLINE_AFTER", 6)
DEFAULT_INTERVAL_MS = _int("FENIKS_INTERVAL_MS", 1000)
PATROL_DWELL_SECONDS = _int("FENIKS_PATROL_DWELL", 10)
