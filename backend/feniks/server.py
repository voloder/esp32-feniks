"""FENIKS backend: receives photos, runs detection, serves the dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config
from .alerts import AlertManager
from .detector import FireDetector, Result

log = logging.getLogger("feniks")

STATIC_DIR = Path(__file__).resolve().parent / "static"
PAN_MIN, PAN_MAX = 45, 135
FRAMESIZES = {5: "QVGA 320x240", 8: "VGA 640x480", 9: "SVGA 800x600", 10: "XGA 1024x768", 11: "HD 1280x720"}


# ==========================================================================
#  Cameras
# ==========================================================================

@dataclass
class Camera:
    id: str
    name: str
    location: str = ""
    lat: float | None = None
    lon: float | None = None
    heading: float = 0.0          # compass direction the camera faces at pan 90
    fov: float = 66.0             # horizontal field of view in degrees
    pan_direction: int = 1        # +1 if a higher pan angle turns the camera clockwise

    # commands sent back to the camera
    pan_target: int = 90
    flash: bool = False
    interval_ms: int = config.DEFAULT_INTERVAL_MS
    framesize: int = 8
    quality: int = 12

    # patrol
    patrol: bool = False
    patrol_positions: list[int] = field(default_factory=lambda: [60, 90, 120])
    patrol_index: int = 1
    patrol_next: float = 0.0

    # telemetry
    last_seen: float = 0.0
    rssi: int | None = None
    pan: int | None = None
    uptime: int | None = None
    firmware: str | None = None
    free_heap: int | None = None
    frame_times: deque = field(default_factory=lambda: deque(maxlen=30))
    frames_total: int = 0
    upload_kb: float = 0.0

    # images
    seq: int = 0
    pending: bytes | None = None
    pending_seq: int = 0
    analyzed: OrderedDict = field(default_factory=OrderedDict)   # seq -> jpeg bytes
    last_result: dict | None = None

    def online(self) -> bool:
        return time.time() - self.last_seen < config.OFFLINE_AFTER_SECONDS

    def fps(self) -> float:
        t = [x for x in self.frame_times if time.time() - x < 10]
        if len(t) < 2:
            return 0.0
        return round((len(t) - 1) / (t[-1] - t[0]), 2) if t[-1] > t[0] else 0.0

    def bearing_of(self, box_center_x: float | None = None, pan: int | None = None) -> float:
        pan = self.pan if pan is None else pan
        pan = 90 if pan is None else pan
        offset = 0.0 if box_center_x is None else (box_center_x - 0.5) * self.fov
        return round((self.heading + self.pan_direction * (pan - 90) + offset) % 360, 1)

    def commands(self) -> str:
        return (f"pan={self.pan_target}\nflash={int(self.flash)}\ninterval={self.interval_ms}\n"
                f"framesize={self.framesize}\nquality={self.quality}\n")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "location": self.location,
            "lat": self.lat, "lon": self.lon, "heading": self.heading, "fov": self.fov,
            "online": self.online(), "last_seen": self.last_seen or None,
            "rssi": self.rssi, "pan": self.pan, "pan_target": self.pan_target,
            "pan_min": PAN_MIN, "pan_max": PAN_MAX,
            "bearing": self.bearing_of(),
            "flash": self.flash, "patrol": self.patrol, "patrol_positions": self.patrol_positions,
            "framesize": self.framesize, "framesizes": FRAMESIZES,
            "interval_ms": self.interval_ms, "fps": self.fps(),
            "uptime": self.uptime, "firmware": self.firmware, "free_heap": self.free_heap,
            "frames_total": self.frames_total, "upload_kb": round(self.upload_kb, 1),
            "seq": self.seq, "last_result": self.last_result,
        }


class Registry:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.cameras: dict[str, Camera] = {}
        self.lock = threading.RLock()
        if path.exists():
            for cam_id, meta in json.loads(path.read_text(encoding="utf-8")).items():
                self.cameras[cam_id] = Camera(id=cam_id, **meta)

    def get(self, cam_id: str, create: bool = False) -> Camera | None:
        with self.lock:
            cam = self.cameras.get(cam_id)
            if cam is None and create:
                cam = Camera(id=cam_id, name=cam_id)
                self.cameras[cam_id] = cam
                log.info("New camera registered: %s", cam_id)
            return cam


# ==========================================================================
#  WebSocket hub
# ==========================================================================

class Hub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    async def broadcast(self, message: dict) -> None:
        data = json.dumps(message)
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def broadcast_threadsafe(self, message: dict) -> None:
        if self.loop:
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)


# ==========================================================================
#  App
# ==========================================================================

config.DATA_DIR.mkdir(parents=True, exist_ok=True)
registry = Registry(config.CAMERAS_FILE)
alerts = AlertManager(config.DATA_DIR / "feniks.db", config.DATA_DIR / "snapshots")
hub = Hub()
detector: FireDetector | None = None
detector_error: str | None = None
work_ready = threading.Condition()

app = FastAPI(title="FENIKS wildfire detection")


def _load_detector() -> None:
    global detector, detector_error
    try:
        detector = FireDetector()
    except Exception as exc:  # shown on the dashboard
        detector_error = str(exc)
        log.exception("Could not load the detection model")


def _worker() -> None:
    """Analyse the newest photo of each camera (older ones are skipped)."""
    while True:
        with work_ready:
            work_ready.wait(timeout=1.0)
        with registry.lock:
            jobs = [(cam, cam.pending, cam.pending_seq) for cam in registry.cameras.values() if cam.pending]
            for cam, _, _ in jobs:
                cam.pending = None
        for cam, jpeg, seq in jobs:
            try:
                if detector is None:
                    _show_unanalysed(cam, jpeg, seq)   # model still loading
                else:
                    _analyse(cam, jpeg, seq)
            except Exception:
                log.exception("Analysis failed for %s", cam.id)


def _show_unanalysed(cam: Camera, jpeg: bytes, seq: int) -> None:
    frame_info = {"seq": seq, "time": time.time(), "detections": [], "lighting": None,
                  "inference_ms": None, "width": None, "height": None, "bearing": None}
    with registry.lock:
        cam.analyzed[seq] = jpeg
        while len(cam.analyzed) > 5:
            cam.analyzed.popitem(last=False)
        cam.last_result = frame_info
    hub.broadcast_threadsafe({"type": "frame", "camera": cam.to_dict(), "frame": frame_info})


def _analyse(cam: Camera, jpeg: bytes, seq: int) -> None:
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return
    result: Result = detector.detect(bgr)

    # Approximate compass bearing of the strongest detection.
    bearing = None
    if result.detections:
        top = max(result.detections, key=lambda d: d.confidence)
        bearing = cam.bearing_of((top.box[0] + top.box[2]) / 2)

    events = alerts.process(cam.id, bgr, result, cam.pan, bearing)

    # In low light, show operators the brightened image the model analysed.
    if result.enhanced is not None:
        ok, buf = cv2.imencode(".jpg", result.enhanced, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            jpeg = buf.tobytes()

    frame_info = {
        "seq": seq,
        "time": time.time(),
        "detections": [d.to_dict() for d in result.detections],
        "lighting": result.lighting.to_dict() if result.lighting else None,
        "inference_ms": round(result.inference_ms),
        "width": result.width,
        "height": result.height,
        "bearing": bearing,
    }
    with registry.lock:
        cam.analyzed[seq] = jpeg
        while len(cam.analyzed) > 5:
            cam.analyzed.popitem(last=False)
        cam.last_result = frame_info

    hub.broadcast_threadsafe({"type": "frame", "camera": cam.to_dict(), "frame": frame_info})
    for event, alert in events:
        if event in ("new", "reactivated"):
            log.warning("ALERT %s: %s on %s (%.0f%%)", event, alert["kind"], cam.id, alert["max_confidence"] * 100)
            # Point the camera at the fire and stop patrolling.
            cam.patrol = False
            if alert.get("pan") is not None:
                cam.pan_target = alert["pan"]
        hub.broadcast_threadsafe({"type": "alert", "event": event, "alert": alert})


@app.on_event("startup")
async def startup() -> None:
    hub.loop = asyncio.get_running_loop()
    threading.Thread(target=_load_detector, daemon=True).start()
    threading.Thread(target=_worker, daemon=True).start()
    asyncio.create_task(_housekeeping())


async def _housekeeping() -> None:
    """Every second: end stale alerts, run patrols, publish camera status."""
    tick = 0
    while True:
        await asyncio.sleep(1.0)
        tick += 1
        for event, alert in alerts.tick():
            await hub.broadcast({"type": "alert", "event": event, "alert": alert})

        now = time.time()
        with registry.lock:
            for cam in registry.cameras.values():
                if cam.patrol and cam.online() and now >= cam.patrol_next:
                    cam.patrol_index = (cam.patrol_index + 1) % len(cam.patrol_positions)
                    cam.pan_target = cam.patrol_positions[cam.patrol_index]
                    cam.patrol_next = now + config.PATROL_DWELL_SECONDS
                    alerts.reset_window(cam.id)

        if tick % 2 == 0:
            await hub.broadcast({"type": "cameras", "cameras": [c.to_dict() for c in registry.cameras.values()],
                                 "model": _model_status()})


def _model_status() -> dict:
    return {
        "ready": detector is not None,
        "error": detector_error,
        "name": config.MODEL_PATH or f"{config.MODEL_REPO}/{config.MODEL_FILE}",
    }


# ---------------------------------------------------------------- camera API

@app.post("/api/cameras/{cam_id}/frame")
async def upload_frame(cam_id: str, request: Request) -> PlainTextResponse:
    jpeg = await request.body()
    if len(jpeg) < 100 or jpeg[:2] != b"\xff\xd8":
        raise HTTPException(400, "Expected a JPEG image")
    h = request.headers
    with registry.lock:
        cam = registry.get(cam_id, create=True)
        cam.last_seen = time.time()
        cam.frame_times.append(cam.last_seen)
        cam.frames_total += 1
        cam.upload_kb = len(jpeg) / 1024
        cam.rssi = int(h["x-rssi"]) if "x-rssi" in h else cam.rssi
        cam.pan = int(h["x-pan"]) if "x-pan" in h else cam.pan
        cam.uptime = int(h["x-uptime"]) if "x-uptime" in h else cam.uptime
        cam.free_heap = int(h["x-free-heap"]) if "x-free-heap" in h else cam.free_heap
        cam.firmware = h.get("x-firmware", cam.firmware)
        cam.seq += 1
        cam.pending = jpeg
        cam.pending_seq = cam.seq
        reply = cam.commands()
    with work_ready:
        work_ready.notify()
    return PlainTextResponse(reply)


@app.get("/api/cameras/{cam_id}/image.jpg")
def camera_image(cam_id: str, seq: int | None = None) -> Response:
    cam = registry.get(cam_id)
    if not cam or not cam.analyzed:
        raise HTTPException(404, "No image yet")
    with registry.lock:
        jpeg = cam.analyzed.get(seq) if seq is not None else None
        if jpeg is None:
            jpeg = next(reversed(cam.analyzed.values()))
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/cameras/{cam_id}/command")
async def camera_command(cam_id: str, request: Request) -> dict:
    cam = registry.get(cam_id)
    if not cam:
        raise HTTPException(404, "Unknown camera")
    body = await request.json()
    with registry.lock:
        if "pan" in body:
            cam.pan_target = max(PAN_MIN, min(PAN_MAX, int(body["pan"])))
            cam.patrol = False
            alerts.reset_window(cam.id)
        if "pan_step" in body:
            base = cam.pan_target
            cam.pan_target = max(PAN_MIN, min(PAN_MAX, base + int(body["pan_step"])))
            cam.patrol = False
            alerts.reset_window(cam.id)
        if "flash" in body:
            cam.flash = bool(body["flash"])
        if "patrol" in body:
            cam.patrol = bool(body["patrol"])
            cam.patrol_next = 0
        if "framesize" in body and int(body["framesize"]) in FRAMESIZES:
            cam.framesize = int(body["framesize"])
        if "interval_ms" in body:
            cam.interval_ms = max(200, min(60000, int(body["interval_ms"])))
        data = cam.to_dict()
    await hub.broadcast({"type": "cameras", "cameras": [c.to_dict() for c in registry.cameras.values()],
                         "model": _model_status()})
    return data


# ----------------------------------------------------------------- alert API

@app.get("/api/alerts")
def list_alerts(limit: int = 100) -> list[dict]:
    return alerts.list(limit)


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge(alert_id: int) -> dict:
    alert = alerts.acknowledge(alert_id)
    if not alert:
        raise HTTPException(404)
    await hub.broadcast({"type": "alert", "event": "update", "alert": alert})
    return alert


@app.post("/api/alerts/{alert_id}/resolve")
async def resolve(alert_id: int, request: Request) -> dict:
    body = await request.json()
    try:
        alert = alerts.resolve(alert_id, body.get("resolution", ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if not alert:
        raise HTTPException(404)
    await hub.broadcast({"type": "alert", "event": "update", "alert": alert})
    return alert


@app.get("/api/alerts/{alert_id}/snapshot.jpg")
def snapshot(alert_id: int) -> FileResponse:
    alert = alerts.get(alert_id)
    if not alert or not alert["snapshot"]:
        raise HTTPException(404)
    return FileResponse(config.DATA_DIR / "snapshots" / alert["snapshot"], media_type="image/jpeg")


# ------------------------------------------------------------- state + live

@app.get("/api/state")
def state() -> dict:
    return {
        "cameras": [c.to_dict() for c in registry.cameras.values()],
        "alerts": alerts.list(100),
        "model": _model_status(),
        "server_time": time.time(),
    }


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    hub.clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "state", **state()}))
        while True:
            await ws.receive_text()   # keep-alive pings from the dashboard
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(ws)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
