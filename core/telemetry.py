"""Read-only, session-scoped classroom instruments. All sensor reads stay in Webots."""

import json
import math
import secrets
import time
import webbrowser
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from core.classroom import encode_camera
from core.classroom_map import LABELS
from core.interaction import InteractionRecorder
from core.room_memory import place_name
from core.voice_health import voice_status


def measure(value, digits=3):
    return round(value, digits) if math.isfinite(value) else None


def thumbnail(camera):
    # Subsample BGRA before encoding. Only the simulated head camera is read.
    w, h = camera.getWidth(), camera.getHeight()
    pixels = camera.getImage()
    if not pixels or len(pixels) != w * h * 4 or min(w, h) < 2:
        return None
    small = bytearray((w // 2) * (h // 2) * 4)
    for row in range(h // 2):
        start = 8 * row * w
        offset = row * (w // 2) * 4
        for channel in range(3):
            small[offset + channel : offset + 4 * (w // 2) : 4] = pixels[
                start + channel : start + 8 * (w // 2) : 8
            ]
    return b64encode(encode_camera(w // 2, h // 2, small)).decode("ascii")


def step_name(step):
    kind, _, key = step.partition("_")
    if kind in {"go", "face"}:
        return ("Approach " if kind == "go" else "Face ") + place_name(key)
    return step.replace("_", " ").capitalize()


def snapshot(c):
    """Allow-list numerical signals and known labels. No dialogue or model replies."""
    room = c.room
    drive = room.drive
    x, y = c.gps.getValues()[:2]
    yaw = c.imu.getRollPitchYaw()[2]
    scan = drive.lidar.getRangeImage()
    state = (
        "Locked"
        if c.emergency_stop
        else "Map unavailable"
        if not getattr(drive, "map_valid", True)
        else "Awaiting confirmation"
        if room.proposed or room.offer
        else "Clarifying"
        if room.clarify
        else "Reading"
        if room.waiting_image
        else "Thinking"
        if c.dialogue_pending_epoch is not None
        else "Waiting for clearance"
        if getattr(drive, "clearance_deadline", None) is not None
        else "Moving"
        if drive.key
        else "Speaking"
        if c.last_speaker_playback_state
        else "Acting"
        if room.current
        else "Paused"
        if room.saved
        else "Ready"
    )
    steps = room.proposed or (([room.current] if room.current else []) + room.queue)
    if state == "Paused":
        steps = room.saved[0].steps
    return {
        "time": measure(c.robot.getTime(), 2),
        "mode": c.mode,
        "state": state,
        "pose": [measure(x), measure(y), measure(yaw)],
        "joints": [measure(math.degrees(sensor.getValue()), 1) for sensor in c.pose_sensors],
        "commanded": [measure(math.degrees(v), 1) for v in getattr(c, "commanded_joints", ())],
        "mood": c.emotion,
        "speaking": bool(c.last_speaker_playback_state),
        "mic": bool(c.voice_input_active),
        "voice": voice_status(c),
        "range": None if c.range_fault_injected else measure(c.range_sensor.getValue()),
        "lidar": [] if scan is None else [measure(d) if 0.025 <= d <= 4 else None for d in scan],
        "furniture": {k: [r.x, r.y, r.dx, r.dy] for k, r in drive.rects.items()},
        "route": list(drive.route),
        "target": place_name(drive.key) if drive.key else None,
        "steps": [step_name(s) for s in steps],
        "replans": drive.replans if drive.key else 0,
        "changes": [
            {
                "name": place_name(e.key),
                "from": e.before,
                "to": e.after,
                "distance": round(e.distance, 2),
                "at": round(e.time, 1),
            }
            for e in list(room.memory.changes)[-3:]
        ],
        "view": [
            LABELS[k]
            for k in ("shelf", "desk", "screen", "board")
            if "scene-" + k in c.latest_recognition
        ],
        "interaction": (
            c.interaction.snapshot()
            if isinstance(getattr(c, "interaction", None), InteractionRecorder)
            else None
        ),
    }


class Instruments:
    def __init__(self):
        self.server = None
        self.payload = b"{}"
        self.next_tick = self.next_frame = 0.0
        self.image = None

    def open(self, c):
        if not self.server:
            html = Path(__file__).with_name("instruments.html").read_bytes()
            path = "/" + secrets.token_urlsafe(24) + "/"
            source = self

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def do_POST(self):
                    # Discard a small request body before closing. On Windows an
                    # unread body can cause a reset before the client gets the error.
                    length = self.headers.get("Content-Length", "")
                    if length.isascii() and length.isdecimal() and len(length) <= 4:
                        self.connection.settimeout(0.5)
                        try:
                            self.rfile.read(min(int(length), 4096))
                        except OSError:
                            return
                    self.send_error(405)

                def do_GET(self):
                    if self.headers.get("Host") != self.server.host or self.path not in (
                        path,
                        path + "state",
                    ):
                        self.send_error(404)
                        return
                    data, mime = (
                        (html, "text/html; charset=utf-8")
                        if self.path == path
                        else (source.payload, "application/json")
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'",
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self.server.host = "127.0.0.1:" + str(self.server.server_port)
            self.url = "http://" + self.server.host + path
            Thread(
                target=self.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
            ).start()
        self.update(c)
        Thread(target=webbrowser.open, args=(self.url,), daemon=True).start()

    def update(self, c):
        now = time.monotonic()
        if self.server is None or now < self.next_tick:
            return
        self.next_tick = now + 0.125
        state = snapshot(c)
        if now >= self.next_frame:
            self.image = thumbnail(c.camera)
            self.next_frame = now + 0.33
        state["image"] = self.image
        self.payload = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()

    def close(self):
        if self.server is not None:
            active = self.server
            self.server = None
            active.shutdown()
            active.server_close()
            self.payload = b"{}"
            self.image = None
            self.next_tick = self.next_frame = 0.0
