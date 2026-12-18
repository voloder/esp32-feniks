"""
FENIKS - trash / litter detection demo server

Same camera and same sketch as server.py (the ESP32 POSTs a photo to /upload
every second), but this server looks for litter on the ground instead of fire.
For every photo the server:
  1. runs the AI model on it and draws a box around every piece of litter,
  2. saves an event (with the photo) in the database when litter appears or disappears,
  3. answers the camera with the angle and flash it should use:
         angle=90
         flash=0

The dashboard (http://localhost:8000) shows the latest photo, what was found,
the event log with photos, and buttons to turn the camera and switch the flash.

Run:  python server_trash.py      (run server.py OR this one, not both: same port)
"""

import sqlite3
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PORT = 8000
MIN_CONFIDENCE = 0.30           # the model's author found 0.30 works best
TRASH_TIMEOUT = 5               # seconds without litter before we say "area is clean"
ANGLE_MIN, ANGLE_MAX = 45, 135
DB_FILE = "trash.db"

# ---------------------------------------------------------------------------
# Database
# One table with every event. Litter events also store the photo (as JPEG bytes).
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
# A pretrained YOLO11 model, fine-tuned on TACO (Trash Annotations in Context):
# photos of litter on grass, soil, pavement and roads. It knows 8 kinds of litter:
# bottle, can, plastic_bag_wrapper, paper_carton, cap_lid, straw, cup, other.
# It is downloaded once, the first time the server starts.
# ---------------------------------------------------------------------------
print("Loading AI model...")
model = YOLO(hf_hub_download("Shreya2911/ai-vision-litter-yolo11", "yolo_taco_v2_s640.pt"))
print("Model ready. It knows these classes:", model.names)

# ---------------------------------------------------------------------------
# Shared state (lives in memory while the server runs)
# ---------------------------------------------------------------------------
camera = {"angle": 90, "flash": False}   # what the ESP32 should do
latest_photo = None       # last photo with boxes drawn on it (JPEG bytes)
last_photo_time = 0       # when the camera last sent a photo
last_trash_time = 0       # when litter was last seen
trash_visible = False     # is there litter in view right now?
summary = ""              # what is in the latest photo, e.g. "2 can, 1 bottle"


def detect_trash(image):
    """Run the AI model on the photo and draw a box around every piece of litter.
    Returns a short summary like "2 can, 1 bottle", or "" if nothing was found."""
    result = model(image, conf=MIN_CONFIDENCE, verbose=False)[0]
    found = Counter()
    for box in result.boxes:
        name = model.names[int(box.cls)]
        confidence = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), 3)
        cv2.putText(image, f"{name} {confidence:.0%}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        found[name] += 1
    return ", ".join(f"{count} {name}" for name, count in found.most_common())


def check_photo(jpeg_bytes):
    """Run the litter detection on one photo and update the state and the log."""
    global latest_photo, last_photo_time, last_trash_time, trash_visible, summary

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return

    summary = detect_trash(image)
    latest_photo = cv2.imencode(".jpg", image)[1].tobytes()
    now = time.time()
    last_photo_time = now

    if summary:
        last_trash_time = now

    # Save an event only when the situation changes, not every second.
    if summary and not trash_visible:
        trash_visible = True
        log_event(f"LITTER FOUND: {summary}, camera angle {camera['angle']}",
                  photo=latest_photo)
    elif trash_visible and now - last_trash_time > TRASH_TIMEOUT:
        trash_visible = False
        log_event("Area is clean")


app = Flask(__name__)


# ---------------------------------------------------------------------------
# The camera calls this every second.
# Request:  the photo as JPEG bytes
# Response: what the camera should do, as plain text:
#               angle=90
#               flash=0
# ---------------------------------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload():
    if not request.data:
        return "No photo received", 400
    check_photo(request.data)
    return f"angle={camera['angle']}\nflash={int(camera['flash'])}\n"


# ---------------------------------------------------------------------------
# Used by the dashboard
# ---------------------------------------------------------------------------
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
        trash=bool(summary),
        summary=summary,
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
    return render_template("dashboard_trash.html")


if __name__ == "__main__":
    log_event("Server started")
    # host="0.0.0.0" lets the ESP32 (and other devices) reach the server over WiFi
    app.run(host="0.0.0.0", port=PORT, threaded=True)
