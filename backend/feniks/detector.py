"""Fire and smoke detection.

Pipeline for every photo:

1. Measure the lighting (brightness and contrast) to classify the scene as
   day, dusk, night, or washed out (haze / overexposure).
2. Run the pretrained YOLO fire/smoke model on the original photo.
3. If the lighting is poor, also run it on a corrected copy
   (gamma + CLAHE local contrast) and merge the results, so smoke that is
   too dark or too faint in the original can still be found.
4. At night, additionally look for bright fire-coloured glow, since flames
   at night are mostly a bright orange blob the model may not recognise.

Temporal confirmation (needing several frames in a row) happens in
alerts.py, not here.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config

log = logging.getLogger("feniks.detector")


@dataclass
class Detection:
    kind: str            # "fire" or "smoke"
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, normalised 0..1
    source: str = "model"  # "model", "model-enhanced" or "night-glow"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "confidence": round(self.confidence, 3),
            "box": [round(v, 4) for v in self.box],
            "source": self.source,
        }


@dataclass
class Lighting:
    brightness: float     # mean luminance 0..255
    contrast: float       # luminance standard deviation
    mode: str             # "day", "dusk", "night", "washed-out"
    enhanced: bool = False

    def to_dict(self) -> dict:
        return {
            "brightness": round(self.brightness, 1),
            "contrast": round(self.contrast, 1),
            "mode": self.mode,
            "enhanced": self.enhanced,
        }


@dataclass
class Result:
    detections: list[Detection] = field(default_factory=list)
    lighting: Lighting | None = None
    inference_ms: float = 0.0
    width: int = 0
    height: int = 0
    # Brightened copy used for low light (shown to operators instead of a black photo).
    enhanced: np.ndarray | None = None


# --------------------------------------------------------------------------
# Lighting analysis and correction
# --------------------------------------------------------------------------

def analyse_lighting(bgr: np.ndarray) -> Lighting:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    if brightness < config.NIGHT_BRIGHTNESS:
        mode = "night"
    elif brightness < config.DUSK_BRIGHTNESS:
        mode = "dusk"
    elif brightness > 170 or contrast < 30:
        mode = "washed-out"
    else:
        mode = "day"
    return Lighting(brightness, contrast, mode)


def denoise(bgr: np.ndarray) -> np.ndarray:
    # Edge-preserving smoothing: removes sensor noise but keeps smoke edges.
    # (Chosen over non-local means: similar accuracy, ~4x faster.)
    return cv2.bilateralFilter(bgr, 5, 40, 5)


def enhance(bgr: np.ndarray, lighting: Lighting) -> np.ndarray:
    """Return a corrected copy for dark or low-contrast scenes."""
    img = bgr
    if lighting.mode in ("night", "dusk"):
        # Gamma correction lifts the shadows towards a normal mid-grey.
        target = 110.0
        mean = max(lighting.brightness, 1.0) / 255.0
        gamma = np.clip(np.log(target / 255.0) / np.log(mean), 0.25, 1.0)
        lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0).clip(0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
        # Light denoising: high sensor gain at night produces a lot of noise.
        img = denoise(img)

    # Local contrast (CLAHE) on the lightness channel only, so colours
    # (important for fire) are not distorted.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clip = 3.0 if lighting.mode in ("night", "washed-out") else 2.0
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------
# Night glow (bright fire-coloured regions in a dark scene)
# --------------------------------------------------------------------------

def find_night_glow(bgr: np.ndarray) -> list[Detection]:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    # Orange/red/yellow (OpenCV hue 0..180) that is bright and fairly saturated.
    fire_hue = (hue <= 35) | (hue >= 170)
    mask = (fire_hue & (sat >= 70) & (val >= 160)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = config.GLOW_MIN_AREA * w * h
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        # Bigger glow = more confident, but capped: this is a heuristic.
        conf = float(min(0.6, 0.35 + area / (w * h) * 20))
        found.append(Detection(
            "fire", conf,
            (x / w, y / h, (x + bw) / w, (y + bh) / h),
            "night-glow",
        ))
    return found


# --------------------------------------------------------------------------
# Merging (non-maximum suppression across original + enhanced runs)
# --------------------------------------------------------------------------

def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def merge(detections: list[Detection], iou: float = 0.45) -> list[Detection]:
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(d.kind != det.kind or _iou(d.box, det.box) < iou for d in kept):
            kept.append(det)
    return kept


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------

class FireDetector:
    def __init__(self) -> None:
        from ultralytics import YOLO  # imported here: slow import

        path = config.MODEL_PATH
        if not path:
            from huggingface_hub import hf_hub_download
            log.info("Downloading model %s/%s (first run only)...", config.MODEL_REPO, config.MODEL_FILE)
            path = hf_hub_download(config.MODEL_REPO, config.MODEL_FILE)
        self.model = YOLO(path)
        self.names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        log.info("Model loaded: %s, classes %s", path, self.names)
        # Warm-up so the first real photo isn't slow.
        self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)

    def _kind(self, cls_id: int) -> str | None:
        name = self.names.get(cls_id, "")
        if "smoke" in name:
            return "smoke"
        if "fire" in name or "flame" in name:
            return "fire"
        return None

    def _run_model(self, bgr: np.ndarray, source: str) -> list[Detection]:
        h, w = bgr.shape[:2]
        result = self.model.predict(
            bgr, conf=min(config.FIRE_CONFIDENCE, config.SMOKE_CONFIDENCE),
            imgsz=config.IMAGE_SIZE, verbose=False,
        )[0]
        found = []
        for box in result.boxes:
            kind = self._kind(int(box.cls))
            conf = float(box.conf)
            if kind is None:
                continue
            threshold = config.FIRE_CONFIDENCE if kind == "fire" else config.SMOKE_CONFIDENCE
            if conf < threshold:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            found.append(Detection(kind, conf, (x1 / w, y1 / h, x2 / w, y2 / h), source))
        return found

    def detect(self, bgr: np.ndarray) -> Result:
        start = time.perf_counter()
        lighting = analyse_lighting(bgr)
        detections = self._run_model(bgr, "model")
        enhanced = None

        if lighting.mode != "day":
            enhanced = enhance(bgr, lighting)
            lighting.enhanced = True
            detections += self._run_model(enhanced, "model-enhanced")

        if lighting.mode == "night" and config.NIGHT_GLOW:
            detections += find_night_glow(bgr)

        h, w = bgr.shape[:2]
        return Result(
            detections=merge(detections),
            lighting=lighting,
            inference_ms=(time.perf_counter() - start) * 1000,
            width=w,
            height=h,
            enhanced=enhanced if lighting.mode in ("night", "dusk") else None,
        )


def draw(bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Annotated copy of the photo, used for alert snapshots."""
    img = bgr.copy()
    h, w = img.shape[:2]
    for d in detections:
        color = (0, 0, 255) if d.kind == "fire" else (0, 200, 255)
        x1, y1, x2, y2 = int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w), int(d.box[3] * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.kind.upper()} {d.confidence * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img
