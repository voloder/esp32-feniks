"""Pretend to be a FENIKS camera, for demos and testing without hardware.

Sends photos to the backend exactly like the ESP32 does (one JPEG per
second via HTTP POST), taken from a video file, a folder of images, a
single image or your webcam.

Examples:
    python tools/fake_camera.py wildfire.mp4
    python tools/fake_camera.py photos/ --camera cam2
    python tools/fake_camera.py webcam
    python tools/fake_camera.py wildfire.mp4 --night      # simulate dusk/night

Find wildfire videos and photos for testing on public sites such as
Wikimedia Commons, or use the D-Fire dataset.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def frames_from(source: str, interval: float):
    """Yield BGR frames, roughly one per interval of the source's own time."""
    if source == "webcam":
        cap = cv2.VideoCapture(0)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Could not read from the webcam")
            yield frame
    path = Path(source)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise SystemExit(f"No images in {path}")
        for p in itertools.cycle(files):
            yield cv2.imread(str(p))
    elif path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        while True:
            yield img
    else:
        while True:  # loop the video
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise SystemExit(f"Could not open {path}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            step = max(1, int(round(fps * interval)))
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % step == 0:
                    yield frame
                index += 1
            cap.release()


def simulate_night(bgr: np.ndarray) -> np.ndarray:
    dark = np.power(bgr / 255.0, 2.6) * 0.35
    noise = np.random.normal(0, 0.02, bgr.shape)
    return (np.clip(dark + noise, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, image, folder of images, or 'webcam'")
    ap.add_argument("--server", default="http://localhost:8000", help="backend URL")
    ap.add_argument("--camera", default="cam1", help="camera ID to pretend to be")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between photos")
    ap.add_argument("--width", type=int, default=640, help="resize photos to this width (like the ESP32)")
    ap.add_argument("--night", action="store_true", help="darken photos to simulate dusk/night")
    args = ap.parse_args()

    url = f"{args.server.rstrip('/')}/api/cameras/{args.camera}/frame"
    print(f"Sending photos to {url} every {args.interval} s. Ctrl+C to stop.")
    pan, sent, started = 90, 0, time.time()

    for frame in frames_from(args.source, args.interval):
        t0 = time.time()
        if frame is None:
            continue
        h, w = frame.shape[:2]
        if w != args.width:
            frame = cv2.resize(frame, (args.width, int(h * args.width / w)))
        if args.night:
            frame = simulate_night(frame)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        try:
            r = requests.post(url, data=jpeg.tobytes(), timeout=5, headers={
                "Content-Type": "image/jpeg",
                "X-RSSI": "-55",
                "X-Pan": str(pan),
                "X-Uptime": str(int(time.time() - started)),
                "X-Firmware": "fake-camera",
            })
            r.raise_for_status()
            # Obey the pan command like the real camera would (instantly).
            for line in r.text.splitlines():
                if line.startswith("pan="):
                    pan = int(line[4:])
            sent += 1
            print(f"\rSent {sent} photos, pan {pan}°   ", end="", flush=True)
        except requests.RequestException as exc:
            print(f"\nUpload failed: {exc}", file=sys.stderr)
        time.sleep(max(0.0, args.interval - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
