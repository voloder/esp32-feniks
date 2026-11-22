# FENIKS: wildfire early warning prototype

An ESP32-CAM sends a photo every second to a backend that looks for fire and
smoke with a pretrained AI model. A dashboard for the fire station shows the
live view, raises an alarm with sound and browser notifications, and points
on a map in the direction of the detection.

![Dashboard during an alarm](docs/dashboard-alarm.jpg)

```
 ESP32-CAM  --- photo every 1 s (HTTP POST) --->  Backend (Python)  <--- live updates --->  Dashboard
 + pan servo <-- reply: pan / flash / interval --  YOLO fire & smoke model                  (browser)
```

The camera only ever *sends*, so the same design works unchanged when Wi-Fi is
later replaced by a 4G modem.

## What's in the repo

| Folder | Contents |
|---|---|
| `firmware/feniks_camera/` | ESP32-CAM sketch: photo upload, pan servo, over-the-air updates |
| `backend/` | Detection server and the dashboard (`backend/feniks/static/`) |
| `tools/fake_camera.py` | Sends a video or photos to the backend as if it were a camera (for demos) |

## How detection works

1. **Model:** [`rabahdev/fire-smoke-yolov8n`](https://huggingface.co/rabahdev/fire-smoke-yolov8n),
   a YOLOv8n model trained on the public D-Fire dataset (21,000+ real fire and
   smoke images). It's downloaded automatically on first start. It runs in
   about 100 ms per photo on an ordinary laptop CPU; no graphics card is needed.
2. **Lighting:** every photo is classified as day, dusk, night or washed out
   (haze or overexposure). Unless it's daylight, the backend also analyses a
   corrected copy: brightness lifted with a gamma curve, sensor noise smoothed,
   and local contrast boosted (CLAHE). The results of both are merged. In
   testing on darkened, noisy test images, this found smoke the plain model
   missed (for example confidence 0.23 → 0.74). The dashboard then shows the
   brightened image, so the operator can see what the model saw.
3. **Night glow:** at night, bright orange or yellow regions are also flagged
   as possible fire, because flames in the dark are often just a glowing blob.
   White lights (street lamps, car headlights) are ignored.
4. **Confirmation:** one detection never raises an alarm on its own. An alert
   needs fire or smoke in **3 of the last 5 photos**, which filters out
   one-off mistakes.
5. **Bearing:** from the camera's compass heading, its pan angle and where the
   smoke is in the photo, the backend estimates the direction of the fire and
   draws it on the map.

The camera firmware helps too: automatic exposure with extended low-light
exposure (AEC2), automatic gain up to 16×, and bad-pixel correction.

![Night photo shown brightened](docs/dashboard-night.jpg)

**Limits worth stating in a demo:** the model can miss very faint or distant
smoke, and fog, low cloud, dust or steam can trigger false alarms. That's why
alerts need confirmation over several photos, and why a person confirms each
alert on the dashboard. At night, smoke itself is close to invisible to any
normal camera; only the fire's glow can be seen.

## 1. Run the backend (Windows)

You need [Python 3.10–3.13](https://www.python.org/downloads/) ("Add python.exe to PATH" ticked during install).

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m feniks
```

The first install downloads PyTorch (several hundred MB) and the first start
downloads the model (6 MB). The server then prints:

```
  Dashboard:        http://localhost:8000
  For the camera:   BACKEND_HOST "192.168.1.50", BACKEND_PORT 8000
```

Open the dashboard address in a browser. When Windows Firewall asks whether
Python may accept connections, allow it on **private networks**, otherwise the
camera can't reach the server.

On the dashboard, click **Turn on alarm sound** once (browsers only allow sound
after a click), and allow notifications when asked.

## 2. Flash the camera

1. In `firmware/feniks_camera/`, copy `config.example.h` to **`config.h`** and
   fill in your Wi-Fi name and password, plus the `BACKEND_HOST` address the
   server printed. `config.h` is ignored by git, so your password stays private.
2. Open `feniks_camera.ino` in the Arduino IDE.
3. **Tools → Board:** AI Thinker ESP32-CAM.
   **Tools → Partition Scheme:** *Minimal SPIFFS (1.9MB APP with OTA/128KB SPIFFS)*.
4. Upload over USB once (IO0 to GND, press RST, upload, remove the jumper, press RST).
   After that you can upload over Wi-Fi: pick the network port `feniks-cam1`
   in **Tools → Port**. The password is `camflash` (change `OTA_PASSWORD` in `config.h`).

The small red LED on the back of the camera stays lit while the backend can't
be reached and goes out once photos are being delivered.

**Wiring:** servo signal → IO13, servo + → 5V, servo − → GND. Keep a large
capacitor (1500 µF worked well) on the 5V rail to stop servo current spikes
from resetting the board.

## 3. Demo without a fire

`tools/fake_camera.py` behaves exactly like the ESP32: it sends one photo per
second and follows the pan commands. Run it in a second terminal, from the
repository folder:

```bat
backend\.venv\Scripts\activate
python tools\fake_camera.py wildfire.mp4            REM a wildfire video
python tools\fake_camera.py photos\                 REM a folder of photos
python tools\fake_camera.py wildfire.mp4 --night    REM simulate dusk/night
python tools\fake_camera.py webcam                  REM your laptop webcam
python tools\fake_camera.py wildfire.mp4 --camera cam2   REM a second camera
```

Wildfire videos and photos are available on Wikimedia Commons, or use images
from the D-Fire dataset. Pointing the real camera at a wildfire video playing
on a monitor also works well.

## Using the dashboard

- **Status strip (top):** green when all is clear. It flashes red during an
  unacknowledged alarm and shows the type of detection and its bearing.
- **Open alerts:** each alert has the photo with the strongest detection.
  - *Acknowledge* silences the alarm.
  - *Show* turns the camera to where the alert was seen.
  - Close each alert as *Confirmed fire* or *False alarm*. After a false alarm,
    that camera is silenced for 2 minutes, so the same harmless thing doesn't
    keep re-triggering.
- **Map:** the shaded wedge is the camera's current view. Red or amber lines
  point towards detections (dashed once no longer detected).
- **Camera controls:** pan left/right (hold to keep turning), *Patrol* steps
  through 3 positions every 10 s, plus flash and resolution. A new alert stops
  patrol and keeps the camera pointed at the fire.

## Camera locations

Edit `backend/cameras.json` to set each camera's name, map position and
compass `heading` (the direction it faces at the centre pan position, 0 = north,
90 = east). A camera with an ID that's not in the file still works and appears
automatically, just without a map position.

```json
{
  "cam1": { "name": "Camera 1", "location": "Demo site",
            "lat": 43.8563, "lon": 18.4131, "heading": 180, "fov": 66, "pan_direction": 1 }
}
```

If a higher pan angle turns your camera *anticlockwise*, set `pan_direction` to `-1`.

## Settings

All backend settings can be changed with environment variables, for example
`set FENIKS_SMOKE_CONFIDENCE=0.4` before `python -m feniks`. See
`backend/feniks/config.py` for the full list: confidence thresholds, frames
needed to confirm an alert, how long until an alert counts as ended, port, and
a different model (`FENIKS_MODEL_PATH` takes any Ultralytics model with
fire/flame/smoke classes).

## Toward deployment

- **4G:** a SIM7600 or A7670 modem on the free pins IO14/IO15 can carry the same
  HTTP uploads. Plan for its 2A current spikes: a separate supply path and a
  large capacitor at the modem.
- **Power:** a solar panel and a larger battery, with a longer photo interval
  at night or when nothing is happening (the backend can change the interval).
- **Online backend:** run the server on a cloud machine so the dashboard is
  reachable from any fire station.

## Credits and licences

- Detection model: [rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n), AGPL-3.0.
- Training data: D-Fire dataset (Venâncio et al.).
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), FastAPI, OpenCV, Leaflet, OpenStreetMap.
