# FENIKS: wildfire detection demo

The ESP32-CAM is a small web server. Every second, a Python server asks it for
a photo, uses an AI model to look for flames, draws a box around them, logs when
a fire appears or disappears, and tells the camera where to point.

```
                 GET /capture  (photo, every 1 s)
server.py  ─────────────────────────────────────►  ESP32-CAM
 AI model  ─── GET /servo?angle=90  /flash?on=0 ──►  (servo + flash)
    │
    └──► dashboard in the browser (photo, fire status, log, buttons)
```

## Files

| File | What it does |
|---|---|
| `server.py` | Gets photos from the camera, runs the AI detection, logs events, serves the dashboard |
| `templates/dashboard.html` | The dashboard page |
| `camera/camera.ino` | ESP32-CAM program: answers `/capture`, `/servo` and `/flash` |
| `fire_log.txt` | Created when the server runs; every fire event with date and time |

## How it works

1. **Every second** the server requests a photo from the camera: `GET http://<camera-ip>/capture`.
2. It runs the **AI model** on it: [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n),
   a YOLOv8 model trained on the public D-Fire dataset of fire and smoke photos.
   We only use its *fire* class. Every flame it is at least 35% sure about gets a red box.
3. The server **logs** an event when fire first appears, and again when no fire
   has been seen for 5 seconds. It doesn't log every photo.
4. It then tells the camera the **angle** and **flash** to use:
   `GET /servo?angle=90` and `GET /flash?on=0`.
5. The **dashboard** asks the server for the status once per second (`/status`)
   and shows the latest photo (`/photo.jpg`). Its buttons change the angle or
   flash on the server (`/control`), and the camera gets them within a second.

## Run the server

Python 3.10 or newer:

```bat
pip install -r requirements.txt
python server.py
```

Before starting, set `CAMERA_IP` at the top of `server.py` to the camera's IP
address (the camera prints it in the Serial Monitor; your router's or hotspot's
list of connected devices shows it too).

The first start downloads the AI model (6 MB). Then open **http://localhost:8000**.

## Flash the camera

1. Open `camera/camera.ino` in the Arduino IDE.
2. At the top, fill in `WIFI_SSID` and `WIFI_PASSWORD`.
3. Board: **AI Thinker ESP32-CAM**, Partition Scheme: **Minimal SPIFFS (1.9MB APP with OTA)**.
   Upload once over USB (IO0 to GND, press RST, upload, remove the jumper, press RST).
4. After that you can upload over WiFi (OTA): pick **fire-detection** under Tools → Port.
   The password is `camflash` (set in `OTA_PASSWORD`). Keep the same partition scheme for every upload.
5. The Serial Monitor (115200 baud) shows the camera's IP address. Put it into `CAMERA_IP` in `server.py`.
6. Test it in a browser: `http://<camera-ip>/capture` should show a photo.

## Credits

AI model: rabahdev/fire-smoke-yolov8n (AGPL-3.0), trained on the D-Fire dataset.
Built with Ultralytics YOLO, Flask and OpenCV.
