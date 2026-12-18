"""
FENIKS - wildfire detection demo server

The ESP32 camera is the client: it sends photos to the server (HTTP POST to
/upload) as fast as its WiFi allows. Two things run at the same time:

  * /upload only keeps the newest photo and answers the camera right away
    with the angle and flash it should use, so the camera never waits for the AI:
         angle=90
         flash=0

  * the AI loop (a background thread) takes the newest photo, as fast as the
    computer can, and for each one:
      1. draws a box around any flames,
      2. saves an event (with the photo) in the database when fire appears or disappears,
      3. turns the camera towards the fire, so it stays in the middle of the view.
    Photos that arrive while the AI is busy are skipped: it always works on the newest one.

The dashboard (http://localhost:8000) shows the latest checked photo, the fire
status, the event log with photos, and buttons to turn the camera and switch the flash.

Run:  python server.py
"""

import sqlite3
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from waitress import serve

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PORT = 8000
MIN_CONFIDENCE = 0.35           # the AI must be at least 35% sure it sees fire
FIRE_TIMEOUT = 5                # seconds without fire before we say "fire is gone"
ANGLE_MIN, ANGLE_MAX = 45, 135
FOLLOW_FIRE = True              # turn the camera towards a detected fire
FOLLOW_DIRECTION = 1            # set to -1 if the camera turns away from the fire
BOX_COLOR = (0, 0, 255)            # red (OpenCV colors are blue, green, red)
DB_FILE = "feniks.db"

# ---------------------------------------------------------------------------
# Database
# One table with every event. Fire events also store the photo (as JPEG bytes).
# ---------------------------------------------------------------------------
def db():
    return sqlite3.connect(DB_FILE)


with db() as con:
    con.execute("""CREATE TABLE IF NOT EXISTS events (
                       id      INTEGER PRIMARY KEY AUTOINCREMENT,
                       time    TEXT,
                       message TEXT,
                       photo   BLOB
                   )""")


def log_event(message, photo=None):
    """Save an event (and optionally a JPEG photo) in the database."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(now, message)
    with db() as con:
        con.execute("INSERT INTO events (time, message, photo) VALUES (?, ?, ?)",
                    (now, message, photo))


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
newest_photo = None       # newest photo from the camera, not checked by the AI yet
new_photo = threading.Condition()        # wakes up the AI loop when a photo arrives
live_photo = None         # newest photo from the camera, for the live video
latest_photo = None       # last checked photo, with boxes drawn on it (JPEG bytes)
latest_boxes = []         # boxes the AI found in its last checked photo
last_photo_time = 0       # when the camera last sent a photo
upload_times = deque(maxlen=10)   # arrival times of the last 10 photos
check_times = deque(maxlen=10)    # when the AI finished each of the last 10 photos
last_fire_time = 0        # when fire was last seen
fire_visible = False      # is there a fire right now?
fire_confidence = 0.0     # how sure the AI is about the latest photo

def draw_boxes(image, boxes):
    """Draw boxes on the photo. Each box is (x1, y1, x2, y2, label)."""
    for x1, y1, x2, y2, label in boxes:
        cv2.rectangle(image, (x1, y1), (x2, y2), BOX_COLOR, 3)
        cv2.putText(image, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2)


def detect_fire(image):
    """Run the AI model on the photo and find every flame.
    Returns (confidence, x, boxes): confidence and x of the most certain flame,
    where x is its horizontal position: 0 = left edge, 0.5 = middle, 1 = right edge,
    and the boxes to draw. Returns (0, None, []) if there is no fire."""
    result = model(image, conf=MIN_CONFIDENCE, verbose=False)[0]
    best, best_x, boxes = 0.0, None, []
    width = image.shape[1]
    for box in result.boxes:
        class_name = model.names[int(box.cls)].lower()
        if "fire" not in class_name:     # ignore smoke, we only want flames
            continue
        confidence = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append((x1, y1, x2, y2, f"FIRE {confidence:.0%}"))
        if confidence > best:
            best, best_x = confidence, (x1 + x2) / 2 / width
    return best, best_x, boxes


def follow_fire(fire_x):
    """Turn the camera so the fire moves towards the middle of the photo."""
    offset = fire_x - 0.5             # -0.5 = far left, +0.5 = far right
    if abs(offset) < 0.1:             # already close to the middle
        return
    step = round(offset * 30) * FOLLOW_DIRECTION   # up to 15 degrees per photo
    camera["angle"] = max(ANGLE_MIN, min(ANGLE_MAX, camera["angle"] + step))


def check_photo(jpeg_bytes, photo_angle):
    """Run the fire detection on one photo and update the state and the log.
    photo_angle is the servo angle the photo was taken at (-1 = servo was still moving)."""
    global latest_photo, latest_boxes, last_fire_time, fire_visible, fire_confidence

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return

    fire_confidence, fire_x, latest_boxes = detect_fire(image)
    draw_boxes(image, latest_boxes)
    latest_photo = cv2.imencode(".jpg", image)[1].tobytes()
    now = time.time()
    check_times.append(now)

    if fire_confidence > 0:
        last_fire_time = now

    # Save an event only when the situation changes, not for every photo.
    if fire_confidence > 0 and not fire_visible:
        fire_visible = True
        log_event(f"FIRE DETECTED ({fire_confidence:.0%} sure), camera angle {camera['angle']}",
                  photo=latest_photo)
    elif fire_visible and now - last_fire_time > FIRE_TIMEOUT:
        fire_visible = False
        log_event("Fire no longer visible")

    # Turn the camera towards the fire, but only using a photo taken at the
    # angle we last asked for. An older photo would make the camera turn too far.
    if fire_confidence > 0 and FOLLOW_FIRE and photo_angle == camera["angle"]:
        follow_fire(fire_x)


def ai_loop():
    """Runs forever in the background: check the newest photo, as fast as possible."""
    global newest_photo
    while True:
        with new_photo:
            while newest_photo is None:
                new_photo.wait()            # sleep until the camera sends a photo
            jpeg_bytes, photo_angle = newest_photo
            newest_photo = None
        check_photo(jpeg_bytes, photo_angle)


def per_second(times):
    """How many things per second happened, from a list of recent times."""
    if len(times) < 2 or time.time() - times[-1] > 5:
        return 0
    return round((len(times) - 1) / (times[-1] - times[0]), 1)

app = Flask(__name__)


# ---------------------------------------------------------------------------
# The camera calls this for every photo.
# Request:  the photo as JPEG bytes
# Response: what the camera should do, as plain text:
#               angle=90
#               flash=0
# ---------------------------------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload():
    global newest_photo, live_photo, last_photo_time
    if not request.data:
        return "No photo received", 400
    photo_angle = int(request.headers.get("X-Angle", -1))
    with new_photo:
        newest_photo = (request.data, photo_angle)   # replaces a photo the AI hasn't reached yet
        live_photo = request.data
        new_photo.notify_all()      # wake up the AI loop and the live video
    now = time.time()
    if last_photo_time and now - last_photo_time > 0.5:      # to find where freezes come from
        print(datetime.now().strftime("%H:%M:%S"), f"no photo from the camera for {now - last_photo_time:.1f} s")
    last_photo_time = now
    upload_times.append(now)
    return f"angle={camera['angle']}\nflash={int(camera['flash'])}\n"

# ---------------------------------------------------------------------------
# Used by the dashboard
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Live video for the dashboard (MJPEG): every photo the camera sends, as soon
# as it arrives, with the AI's latest boxes drawn on it. The browser shows it
# with a plain <img src="/stream">.
# ---------------------------------------------------------------------------
@app.route("/stream")
def stream():
    def frames():
        shown = None
        while True:
            with new_photo:
                new_photo.wait_for(lambda: live_photo is not shown, timeout=5)
                shown = live_photo
            if shown is None:
                continue
            image = cv2.imdecode(np.frombuffer(shown, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            draw_boxes(image, latest_boxes)
            jpeg = cv2.imencode(".jpg", image)[1].tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                   str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/photo.jpg")
def photo():
    if latest_photo is None:
        return "No photo yet", 404
    return Response(latest_photo, mimetype="image/jpeg")


@app.route("/event_photo/<int:event_id>")
def event_photo(event_id):
    """The photo saved with an event."""
    with db() as con:
        row = con.execute("SELECT photo FROM events WHERE id = ?", (event_id,)).fetchone()
    if row is None or row[0] is None:
        return "No photo for this event", 404
    return Response(row[0], mimetype="image/jpeg")


@app.route("/status")
def status():
    with db() as con:
        rows = con.execute("SELECT id, time, message, photo IS NOT NULL FROM events "
                           "ORDER BY id DESC LIMIT 50").fetchall()
    events = [{"id": r[0], "time": r[1], "message": r[2], "has_photo": bool(r[3])} for r in rows]
    return jsonify(
        fire=fire_visible,
        confidence=round(fire_confidence * 100),
        camera_online=time.time() - last_photo_time < 5,
        camera_fps=per_second(upload_times),
        ai_fps=per_second(check_times),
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
    threading.Thread(target=ai_loop, daemon=True).start()
    # waitress keeps the camera's connection open between photos (Flask's own server doesn't).
    # host="0.0.0.0" lets the ESP32 (and other devices) reach the server over WiFi.
    print(f"Dashboard: http://localhost:{PORT}")
    serve(app, host="0.0.0.0", port=PORT, threads=8)
