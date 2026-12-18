"""
FENIKS - trash / litter detection demo server

Same camera and same sketch as server.py, but this server looks for litter on
the ground instead of fire. Two things run at the same time:

  * /upload only keeps the newest photo and answers the camera right away
    with the angle and flash it should use, so the camera never waits for the AI:
         angle=90
         flash=0

  * the AI loop (a background thread) takes the newest photo, as fast as the
    computer can, draws a box around every piece of litter, and saves an event
    (with the photo) in the database when litter appears or disappears.
    Photos that arrive while the AI is busy are skipped: it always works on the newest one.

The dashboard (http://localhost:8000) shows the latest checked photo, what was
found, the event log with photos, and buttons to turn the camera and switch the flash.

Run:  python server_trash.py      (run server.py OR this one, not both: same port)
"""

import sqlite3
import threading
import time
from collections import Counter, deque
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
MIN_CONFIDENCE = 0.30           # the model's author found 0.30 works best
TRASH_TIMEOUT = 5               # seconds without litter before we say "area is clean"
ANGLE_MIN, ANGLE_MAX = 45, 135
BOX_COLOR = (0, 165, 255)          # orange (OpenCV colors are blue, green, red)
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
newest_photo = None       # newest photo from the camera, not checked by the AI yet
new_photo = threading.Condition()        # wakes up the AI loop when a photo arrives
live_photo = None         # newest photo from the camera, for the live video
latest_photo = None       # last checked photo, with boxes drawn on it (JPEG bytes)
latest_boxes = []         # boxes the AI found in its last checked photo
last_photo_time = 0       # when the camera last sent a photo
upload_times = deque(maxlen=10)   # arrival times of the last 10 photos
check_times = deque(maxlen=10)    # when the AI finished each of the last 10 photos
last_trash_time = 0       # when litter was last seen
trash_visible = False     # is there litter in view right now?
summary = ""              # what is in the latest photo, e.g. "2 can, 1 bottle"


def draw_boxes(image, boxes):
    """Draw boxes on the photo. Each box is (x1, y1, x2, y2, label)."""
    for x1, y1, x2, y2, label in boxes:
        cv2.rectangle(image, (x1, y1), (x2, y2), BOX_COLOR, 3)
        cv2.putText(image, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2)


def detect_trash(image):
    """Run the AI model on the photo and find every piece of litter.
    Returns (summary, boxes): a short summary like "2 can, 1 bottle"
    ("" if nothing was found) and the boxes to draw."""
    result = model(image, conf=MIN_CONFIDENCE, verbose=False)[0]
    found, boxes = Counter(), []
    for box in result.boxes:
        name = model.names[int(box.cls)]
        confidence = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append((x1, y1, x2, y2, f"{name} {confidence:.0%}"))
        found[name] += 1
    return ", ".join(f"{count} {name}" for name, count in found.most_common()), boxes


def check_photo(jpeg_bytes):
    """Run the litter detection on one photo and update the state and the log."""
    global latest_photo, latest_boxes, last_trash_time, trash_visible, summary

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return

    summary, latest_boxes = detect_trash(image)
    draw_boxes(image, latest_boxes)
    latest_photo = cv2.imencode(".jpg", image)[1].tobytes()
    now = time.time()
    check_times.append(now)

    if summary:
        last_trash_time = now

    # Save an event only when the situation changes, not for every photo.
    if summary and not trash_visible:
        trash_visible = True
        log_event(f"LITTER FOUND: {summary}, camera angle {camera['angle']}",
                  photo=latest_photo)
    elif trash_visible and now - last_trash_time > TRASH_TIMEOUT:
        trash_visible = False
        log_event("Area is clean")


def ai_loop():
    """Runs forever in the background: check the newest photo, as fast as possible."""
    global newest_photo
    while True:
        with new_photo:
            while newest_photo is None:
                new_photo.wait()            # sleep until the camera sends a photo
            jpeg_bytes = newest_photo
            newest_photo = None
        check_photo(jpeg_bytes)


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
    with new_photo:
        newest_photo = request.data      # replaces a photo the AI hasn't reached yet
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
        trash=bool(summary),
        summary=summary,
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
    return render_template("dashboard_trash.html")


if __name__ == "__main__":
    log_event("Server started")
    threading.Thread(target=ai_loop, daemon=True).start()
    # waitress keeps the camera's connection open between photos (Flask's own server doesn't).
    # host="0.0.0.0" lets the ESP32 (and other devices) reach the server over WiFi.
    print(f"Dashboard: http://localhost:{PORT}")
    serve(app, host="0.0.0.0", port=PORT, threads=8)
