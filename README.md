# FENIKS: wildfire detection demo

An ESP32-CAM sends a photo to a Python server every second. The server uses
an AI model to look for flames, draws a box around them, logs when a fire
appears or disappears, and tells the camera where to point.

```
ESP32-CAM  ── POST /upload (photo, every 1 s) ──►  server.py ── AI model (YOLOv8)
   ▲                                                  │
   └──────── reply: "angle=90  flash=0" ◄─────────────┘
                                                      │
                               browser ◄── dashboard (photo, fire status, log, buttons)
```

## Files

| File | What it does |
|---|---|
| `server.py` | The whole server: AI detection, the `/upload` endpoint for the camera, and the dashboard |
| `camera/camera.ino` | ESP32-CAM program: takes a photo, sends it, applies the reply |
| `fire_log.txt` | Created when the server runs; every fire event with date and time |

## How it works

1. **Every second** the camera takes a photo and sends it to `/upload` as an HTTP POST.
2. The server runs the **AI model** on it: [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n),
   a YOLOv8 model trained on the public D-Fire dataset of fire and smoke photos.
   We only use its *fire* class. Every flame it is at least 35% sure about gets a red box.
3. The server **logs** an event when fire first appears, and again when no fire
   has been seen for 5 seconds. It doesn't log every photo.
4. The **reply** to the same POST tells the camera everything it needs:
   ```
   angle=90
   flash=0
   ```
   The camera turns the servo to that angle and switches the flash on or off.
5. The **dashboard** asks the server for the status once per second (`/status`)
   and shows the latest photo (`/photo.jpg`). Its buttons send the new angle or
   flash state to `/control`, and the camera receives it in its next reply.

## Run the server

Python 3.10 or newer:

```bat
pip install -r requirements.txt
python server.py
```

The first start downloads the AI model (6 MB). Then open **http://localhost:8000**.
If Windows Firewall asks, allow Python on private networks, so the camera can connect.

To find the IP address for the camera, run `ipconfig` and look for "IPv4 Address".

## Flash the camera

1. Open `camera/camera.ino` in the Arduino IDE.
2. At the top, fill in `WIFI_SSID`, `WIFI_PASSWORD`, and the computer's IP address in `SERVER_URL`.
3. Board: **AI Thinker ESP32-CAM**, Partition Scheme: **Minimal SPIFFS (1.9MB APP with OTA)**.
   Upload once over USB (IO0 to GND, press RST, upload, remove the jumper, press RST).
4. After that you can upload over WiFi (OTA): pick **feniks-camera** under Tools → Port.
   The password is `camflash` (set in `OTA_PASSWORD`). Keep the same partition scheme for every upload.
5. The Serial Monitor (115200 baud) shows the WiFi connection and any upload errors.

## Test without the camera

Send any photo to the server the same way the camera does:

```bat
curl -X POST --data-binary @fire.jpg -H "Content-Type: image/jpeg" http://localhost:8000/upload
```

The reply is the camera's instructions (`angle=90`, `flash=0`), and the dashboard shows the photo with boxes.

## Credits

AI model: rabahdev/fire-smoke-yolov8n (AGPL-3.0), trained on the D-Fire dataset.
Built with Ultralytics YOLO, Flask and OpenCV.
