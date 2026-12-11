"""
FENIKS - wildfire detection demo server

Every second the server:
  1. asks the ESP32 camera for a photo (GET http://<camera>/capture),
  2. runs the AI model on it and draws a box around any flames,
  3. writes an entry to the log when fire appears or disappears,
  4. tells the camera which angle and flash to use
     (GET /servo?angle=90 and GET /flash?on=0).

The dashboard (http://localhost:8000) shows the latest photo, the fire
status, the log, and buttons to turn the camera and switch the flash.

Run:  python server.py
"""

import threading
import time
from datetime import datetime

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template, request
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PORT = 8000
CAMERA_IP = "192.168.137.137"   # IP address of the ESP32 (shown in its Serial Monitor)
INTERVAL = 1                    # seconds between photos
MIN_CONFIDENCE = 0.35      # the AI must be at least 35% sure it sees fire
FIRE_TIMEOUT = 5           # seconds without fire before we say "fire is gone"
LOG_FILE = "fire_log.txt"
ANGLE_MIN, ANGLE_MAX = 45, 135

# ---------------------------------------------------------------------------
# AI model
# A pretrained YOLOv8 model (trained on the D-Fire dataset) that recognises
# "fire" and "smoke". It is downloaded once, the first time the server starts.
# We only use the "fire" class.
# ---------------------------------------------------------------------------
print("Loading AI model...")
model = YOLO(hf_hub_download("rabahdev/fire-smoke-yolov8n", "best.pt"))
print("Model ready. It knows these classes:", model.names)

# ---------------------------------------------------------------------------
# Shared state (lives in memory while the server runs)
# ---------------------------------------------------------------------------
camera = {"angle": 90, "flash": False}   # what the ESP32 should do
latest_photo = None       # last photo with boxes drawn on it (JPEG bytes)
last_photo_time = 0       # when we last got a photo from the camera
last_fire_time = 0        # when fire was last seen
fire_visible = False      # is there a fire right now?
fire_confidence = 0.0     # how sure the AI is about the latest photo
events = []               # log entries shown on the dashboard (newest first)


def log_event(text):
    """Save an event to the log file and show it on the dashboard."""
    line = datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "  " + text
    print(line)
    events.insert(0, line)
    del events[50:]                      # keep the last 50 on the dashboard
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def detect_fire(image):
    """Run the AI model on the photo, draw a red box around every flame,
    and return the highest confidence found (0 if there is no fire)."""
    result = model(image, conf=MIN_CONFIDENCE, verbose=False)[0]
    best = 0.0
    for box in result.boxes:
        class_name = model.names[int(box.cls)].lower()
        if "fire" not in class_name:     # ignore smoke, we only want flames
            continue
        confidence = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(image, f"FIRE {confidence:.0%}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        best = max(best, confidence)
    return best


def check_photo(jpeg_bytes):
    """Run the fire detection on one photo and update the state and the log."""
    global latest_photo, last_photo_time, last_fire_time, fire_visible, fire_confidence

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return

    fire_confidence = detect_fire(image)
    now = time.time()
    if fire_confidence > 0:
        last_fire_time = now

    # Log only when the situation changes, not every second.
    if fire_confidence > 0 and not fire_visible:
        fire_visible = True
        log_event(f"FIRE DETECTED ({fire_confidence:.0%} sure), camera angle {camera['angle']}")
    elif fire_visible and now - last_fire_time > FIRE_TIMEOUT:
        fire_visible = False
        log_event("Fire no longer visible")

    latest_photo = cv2.imencode(".jpg", image)[1].tobytes()
    last_photo_time = now


def camera_loop():
    """Runs in the background: every second, get a photo and send the settings."""
    base = f"http://{CAMERA_IP}"
    while True:
        try:
            photo = requests.get(base + "/capture", timeout=5)
            check_photo(photo.content)
            requests.get(base + "/servo", params={"angle": camera["angle"]}, timeout=5)
            requests.get(base + "/flash", params={"on": int(camera["flash"])}, timeout=5)
        except requests.RequestException:
            print("Camera not reachable at", base)
        time.sleep(INTERVAL)


app = Flask(__name__)


# ---------------------------------------------------------------------------
# Used by the dashboard
# ---------------------------------------------------------------------------
@app.route("/photo.jpg")
def photo():
    if latest_photo is None:
        return "No photo yet", 404
    return Response(latest_photo, mimetype="image/jpeg")


@app.route("/status")
def status():
    return jsonify(
        fire=fire_visible,
        confidence=round(fire_confidence * 100),
        camera_online=time.time() - last_photo_time < 5,
        angle=camera["angle"],
        flash=camera["flash"],
        events=events,
    )


@app.route("/control", methods=["POST"])
def control():
    """Change the camera angle or flash. Body: {"angle": 100} or {"flash": true}"""
    data = request.get_json()
    if "angle" in data:
        camera["angle"] = max(ANGLE_MIN, min(ANGLE_MAX, int(data["angle"])))
    if "flash" in data:
        camera["flash"] = bool(data["flash"])
    return jsonify(camera)


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


if __name__ == "__main__":
    log_event("Server started")
    threading.Thread(target=camera_loop, daemon=True).start()
    # host="0.0.0.0" also lets other devices (e.g. a phone) open the dashboard
    app.run(host="0.0.0.0", port=PORT, threaded=True)
