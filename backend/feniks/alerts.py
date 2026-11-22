"""Alert logic and storage.

A single detection never raises an alarm on its own. For each camera we keep
the last WINDOW_FRAMES results; an alert is raised when CONFIRM_FRAMES of
them contain fire or smoke. The alert stays "active" while detections
continue and becomes "ended" after CLEAR_SECONDS without any. Operators
acknowledge alerts (silences the alarm) and close them as a confirmed fire
or a false alarm.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from . import config
from .detector import Result, draw

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id       TEXT NOT NULL,
    kind            TEXT NOT NULL,          -- fire | smoke | fire+smoke
    severity        TEXT NOT NULL,          -- critical | high
    status          TEXT NOT NULL,          -- active | ended
    resolution      TEXT,                   -- NULL (open) | confirmed | false_alarm
    started_at      REAL NOT NULL,
    last_seen       REAL NOT NULL,
    ended_at        REAL,
    acknowledged_at REAL,
    resolved_at     REAL,
    max_confidence  REAL NOT NULL,
    frames          INTEGER NOT NULL,
    pan             INTEGER,
    bearing         REAL,
    lighting        TEXT,
    sources         TEXT,
    snapshot        TEXT
);
"""


def _severity(kind: str) -> str:
    return "critical" if "fire" in kind else "high"


def _merge_kind(a: str, b: str) -> str:
    kinds = set(a.split("+")) | set(b.split("+"))
    return "+".join(k for k in ("fire", "smoke") if k in kinds)


class AlertManager:
    def __init__(self, db_path: Path, snapshot_dir: Path) -> None:
        self.snapshot_dir = snapshot_dir
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self.windows: dict[str, deque] = {}
        self.snoozed_until: dict[str, float] = {}

    # ------------------------------------------------------------------ utils
    def _row(self, alert_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return dict(row) if row else None

    def _open_for_camera(self, camera_id: str) -> dict | None:
        row = self.db.execute(
            "SELECT * FROM alerts WHERE camera_id = ? AND resolution IS NULL "
            "ORDER BY id DESC LIMIT 1", (camera_id,)).fetchone()
        return dict(row) if row else None

    def _save_snapshot(self, alert_id: int, bgr: np.ndarray, result: Result) -> str:
        name = f"alert_{alert_id}.jpg"
        image = result.enhanced if result.enhanced is not None else bgr
        cv2.imwrite(str(self.snapshot_dir / name), draw(image, result.detections),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        return name

    def reset_window(self, camera_id: str) -> None:
        """Forget recent frames, e.g. after the camera turned to a new view."""
        with self.lock:
            self.windows.pop(camera_id, None)

    # ----------------------------------------------------------------- frames
    def process(self, camera_id: str, bgr: np.ndarray, result: Result,
                pan: int | None, bearing: float | None) -> list[tuple[str, dict]]:
        """Feed one analysed frame. Returns events: ("new" | "update", alert)."""
        now = time.time()
        kinds = {d.kind for d in result.detections}
        best = max((d.confidence for d in result.detections), default=0.0)

        with self.lock:
            window = self.windows.setdefault(camera_id, deque(maxlen=config.WINDOW_FRAMES))
            window.append(kinds)
            hits = sum(1 for k in window if k)
            open_alert = self._open_for_camera(camera_id)
            events: list[tuple[str, dict]] = []

            if not kinds:
                return events

            if open_alert:
                kind = _merge_kind(open_alert["kind"], "+".join(sorted(kinds)))
                sources = set(json.loads(open_alert["sources"] or "[]")) | {d.source for d in result.detections}
                fields = {
                    "last_seen": now,
                    "status": "active",
                    "ended_at": None,
                    "kind": kind,
                    "severity": _severity(kind),
                    "frames": open_alert["frames"] + 1,
                    "sources": json.dumps(sorted(sources)),
                }
                if best > open_alert["max_confidence"]:
                    fields["max_confidence"] = best
                    fields["pan"] = pan
                    fields["bearing"] = bearing
                    fields["lighting"] = result.lighting.mode if result.lighting else None
                    # Keep the snapshot of the most confident frame.
                    if best > open_alert["max_confidence"] + 0.05:
                        fields["snapshot"] = self._save_snapshot(open_alert["id"], bgr, result)
                sets = ", ".join(f"{k} = ?" for k in fields)
                self.db.execute(f"UPDATE alerts SET {sets} WHERE id = ?", (*fields.values(), open_alert["id"]))
                self.db.commit()
                event = "reactivated" if open_alert["status"] == "ended" else "update"
                events.append((event, self._row(open_alert["id"])))
                return events

            if hits < config.CONFIRM_FRAMES:
                return events
            if now < self.snoozed_until.get(camera_id, 0):
                return events

            kind = "+".join(k for k in ("fire", "smoke") if any(k in w for w in window))
            cur = self.db.execute(
                "INSERT INTO alerts (camera_id, kind, severity, status, started_at, last_seen, "
                "max_confidence, frames, pan, bearing, lighting, sources) "
                "VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)",
                (camera_id, kind, _severity(kind), now, now, best, hits, pan, bearing,
                 result.lighting.mode if result.lighting else None,
                 json.dumps(sorted({d.source for d in result.detections}))))
            alert_id = cur.lastrowid
            snapshot = self._save_snapshot(alert_id, bgr, result)
            self.db.execute("UPDATE alerts SET snapshot = ? WHERE id = ?", (snapshot, alert_id))
            self.db.commit()
            events.append(("new", self._row(alert_id)))
            return events

    def tick(self) -> list[tuple[str, dict]]:
        """Mark active alerts as ended when detections have stopped."""
        now = time.time()
        events = []
        with self.lock:
            rows = self.db.execute(
                "SELECT id FROM alerts WHERE status = 'active' AND last_seen < ?",
                (now - config.CLEAR_SECONDS,)).fetchall()
            for (alert_id,) in rows:
                self.db.execute("UPDATE alerts SET status = 'ended', ended_at = ? WHERE id = ?", (now, alert_id))
                self.db.commit()
                events.append(("update", self._row(alert_id)))
        return events

    # -------------------------------------------------------------- operators
    def acknowledge(self, alert_id: int) -> dict | None:
        with self.lock:
            self.db.execute("UPDATE alerts SET acknowledged_at = COALESCE(acknowledged_at, ?) WHERE id = ?",
                            (time.time(), alert_id))
            self.db.commit()
            return self._row(alert_id)

    def resolve(self, alert_id: int, resolution: str) -> dict | None:
        if resolution not in ("confirmed", "false_alarm"):
            raise ValueError("resolution must be 'confirmed' or 'false_alarm'")
        now = time.time()
        with self.lock:
            alert = self._row(alert_id)
            if not alert:
                return None
            self.db.execute(
                "UPDATE alerts SET resolution = ?, resolved_at = ?, status = 'ended', "
                "ended_at = COALESCE(ended_at, ?), acknowledged_at = COALESCE(acknowledged_at, ?) WHERE id = ?",
                (resolution, now, now, now, alert_id))
            self.db.commit()
            self.windows.pop(alert["camera_id"], None)
            if resolution == "false_alarm":
                self.snoozed_until[alert["camera_id"]] = now + config.FALSE_ALARM_SNOOZE_SECONDS
            return self._row(alert_id)

    # ---------------------------------------------------------------- queries
    def list(self, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get(self, alert_id: int) -> dict | None:
        with self.lock:
            return self._row(alert_id)
