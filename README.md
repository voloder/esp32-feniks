# FENIKS: wildfire detection demo

The ESP32-CAM is the client: as fast as it can, it sends photos to a Python server on
the computer. The server uses an AI model to look for flames, draws a box around
them, saves every fire event with its photo in a database, turns the camera to
follow the fire, and answers the camera with the angle and flash it should use.

```
                POST /upload  (photos, nonstop)
ESP32-CAM  ─────────────────────────────────────►  server.py
(servo +   ◄──── reply: "angle=90  flash=0" ──────  AI model + SQLite
 flash)                                                │
                                                       └──► dashboard in the browser
```

## Files

| File | What it does |
|---|---|
| `server.py` | Receives photos, runs the AI detection in the background, saves events, serves the dashboard |
| `templates/dashboard.html` | The dashboard page |
| `camera/camera.ino` | ESP32-CAM program: takes a photo, sends it, applies the reply |
| `feniks.db` | SQLite database, created when the server runs: every event, with the photo for fire events |

## How it works

The camera and the AI never wait for each other:

1. **The camera sends photos nonstop** (`POST /upload`), as fast as its WiFi allows.
   It keeps one connection open (HTTP keep-alive), so it doesn't reconnect for every
   photo. The server answers **right away** with what the camera should do:
   ```
   angle=90
   flash=0
   ```
   To slow the camera down, set `INTERVAL_MS` in `camera.ino` (e.g. 1000 = one photo per second).
2. **The AI runs in its own loop** on the server and always takes the **newest** photo.
   Photos that arrive while it's busy are skipped, so it never falls behind.
   The model is [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n),
   a YOLOv8 model trained on the public D-Fire dataset of fire and smoke photos.
   We only use its *fire* class. Every flame it is at least 35% sure about gets a red box.
3. The server **saves an event** in the SQLite database (`feniks.db`) when fire first
   appears, together with the photo, and again when no fire has been seen for
   5 seconds. It doesn't save every photo.
4. **Follow the fire:** if the flame is left or right of the middle of the photo,
   the server changes the angle a few degrees towards it (further away = bigger
   step, up to 15°), and the camera gets it in its next reply. Each photo carries
   the angle it was taken at (`X-Angle` header, or -1 while the servo is still turning),
   and the server only follows using photos taken at the angle it last asked for.
   Otherwise an old photo would make the camera turn too far. If the camera turns
   *away* from the fire, set `FOLLOW_DIRECTION = -1` in `server.py`.
5. The **dashboard** shows live video (`/stream`, MJPEG): every photo the camera
   sends, as soon as it arrives, with the AI's latest boxes drawn on it. So the video
   runs at the camera's speed even when the AI is slower. It asks for the status once
   per second (`/status`), including how many photos per second the camera sends and
   the AI checks. The event log shows each
   fire event's photo (`/event_photo/<id>`); click it to open it full size. Its buttons
   change the angle or flash on the server (`/control`), and the camera receives
   them in its next reply.

## Run the server

Python 3.10 or newer:

```bat
pip install -r requirements.txt
python server.py
```

The first start downloads the AI model (6 MB). Then open **http://localhost:8000**.
If Windows Firewall asks, allow Python on **private and public** networks
(a Windows hotspot counts as public), otherwise the camera can't reach the server.

## Flash the camera

1. Open `camera/camera.ino` in the Arduino IDE.
2. At the top, fill in `WIFI_SSID`, `WIFI_PASSWORD` and `SERVER_URL`.
   On a Windows hotspot the laptop is `192.168.137.1`; otherwise run `ipconfig`
   and use the "IPv4 Address".
3. Board: **AI Thinker ESP32-CAM**, Partition Scheme: **Minimal SPIFFS (1.9MB APP with OTA)**.
   Upload once over USB (IO0 to GND, press RST, upload, remove the jumper, press RST).
4. After that you can upload over WiFi (OTA): pick **fire-detection** under Tools → Port.
   The password is `camflash` (set in `OTA_PASSWORD`). Keep the same partition scheme for every upload.
5. The Serial Monitor (115200 baud) shows the WiFi connection and any upload errors.
6. **Servo speed:** `SERVO_SPEED` in `camera.ino`, in degrees per second. The default 300
   is about half of an SG90's full speed, which keeps the current spikes on the 5 V rail
   smaller. Lower it if the board still resets or the photo glitches when the servo moves;
   0 = full speed.

## Test without the camera

Send any photo to the server the same way the camera does:

```bat
curl -X POST --data-binary @fire.jpg -H "Content-Type: image/jpeg" http://localhost:8000/upload
```

The reply is the camera's instructions (`angle=…`, `flash=…`), and the dashboard shows the photo with boxes.

## Litter detection (server_trash.py)

Same camera, same sketch, same `/upload`: run `python server_trash.py` instead of
`server.py` (only one at a time, both use port 8000). It looks for litter on the
ground and boxes every piece with its type: bottle, can, plastic_bag_wrapper,
paper_carton, cap_lid, straw, cup or other. It logs "LITTER FOUND: 2 can, 1 bottle"
with the photo when litter appears, and "Area is clean" after 5 seconds without
any. Events go to `trash.db`; the dashboard is `templates/dashboard_trash.html`.
The camera doesn't follow litter; turn it with the dashboard buttons.

Model: [`Shreya2911/ai-vision-litter-yolo11`](https://huggingface.co/Shreya2911/ai-vision-litter-yolo11)
(YOLO11s fine-tuned on the TACO litter dataset, AGPL-3.0). It works best when the
litter fills a decent part of the photo: point the camera down at the ground from
about 1 m.

## Credits

AI models: rabahdev/fire-smoke-yolov8n (AGPL-3.0, D-Fire dataset) and
Shreya2911/ai-vision-litter-yolo11 (AGPL-3.0, TACO dataset).
Built with Ultralytics YOLO, Flask and OpenCV.
