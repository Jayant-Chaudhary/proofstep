"""ProofStep Executor V0 — runs on the Arduino UNO Q.

Phone /camera  --WSS binary JPEG-->  latest-frame slot  -->  processing thread
  (ArUco + MediaPipe -> features -> OCTAR -> world state -> validator)
  -->  JSONL log + /ws/dashboard (state 10 Hz, preview 5 Hz)  -->  laptop /dashboard

Timestamp basis: the phone estimates its clock offset to the board (NTP-style sync
message) and sends capture timestamps already converted to board epoch ms, so latency =
board_time_processed - capture_ts is measured on one clock (± sync error, reported)."""
import asyncio
import json
import os
import resource
import struct
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

import config
from executor.experiment import base_size, object_dims, scale_zones
from executor.logger import EventLogger
from executor.octar import Octar
from executor.validator import Validator, layout_errors, min_rectangle
from executor.world_state import WorldState
from perception.aruco import ArucoDetector, box_observations
from perception.calibration import Calibration
from perception.features import PairHistory, compute_features
from perception.tracking import BoxTracker, HandTracker


def wall_ms():
    return time.time() * 1000.0


def mono_ms():
    return time.monotonic() * 1000.0


# ---------------------------------------------------------------------------
class FrameSlot:
    """Bounded latest-frame slot: the receiver overwrites, never waits."""

    def __init__(self):
        self.cv = threading.Condition()
        self.item = None
        self.received = 0
        self.dropped = 0
        self.recv_times = deque(maxlen=60)

    def put(self, item):
        with self.cv:
            if self.item is not None:
                self.dropped += 1          # obsolete frame never processed
            self.item = item
            self.received += 1
            self.recv_times.append(mono_ms())
            self.cv.notify()

    def take(self, timeout):
        with self.cv:
            if self.item is None:
                self.cv.wait(timeout)
            item, self.item = self.item, None
            return item

    def fps(self):
        t = list(self.recv_times)
        return 0.0 if len(t) < 2 or t[-1] == t[0] else (len(t) - 1) * 1000.0 / (t[-1] - t[0])


class Ema:
    def __init__(self, a=0.2):
        self.a, self.v = a, None

    def add(self, x):
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


class SysStats:
    def __init__(self):
        self.last = (time.monotonic(), os.times())
        self.cpu = 0.0

    def sample(self):
        now, t = time.monotonic(), os.times()
        lt, lc = self.last
        if now - lt >= 1.0:
            used = (t.user + t.system) - (lc.user + lc.system)
            self.cpu = 100.0 * used / (now - lt)
            self.last = (now, t)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        avail = None
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable"):
                        avail = int(line.split()[1]) / 1024.0
        except OSError:
            pass
        cur_rss = None
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        cur_rss = int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return {"cpu_pct": round(self.cpu, 1), "rss_mb": round(cur_rss or rss, 1),
                "mem_avail_mb": None if avail is None else round(avail),
                "load": [round(x, 2) for x in os.getloadavg()], "cores": os.cpu_count()}


class HandWorker:
    """MediaPipe on its own core: always processes the newest submitted frame; results
    carry the timestamp of the frame they came from. Never blocks the main loop."""

    def __init__(self, detector):
        self.det = detector
        self.cv = threading.Condition()
        self.job = None
        self.result = None
        self.last_ts = None
        self.ms = Ema()
        threading.Thread(target=self._run, daemon=True, name="hands").start()

    def submit(self, bgr, ts):
        with self.cv:
            self.job = (bgr, ts)        # overwrite: only the latest frame matters
            self.cv.notify()

    def take_result(self):
        with self.cv:
            r, self.result = self.result, None
            return r

    def _run(self):
        while True:
            with self.cv:
                while self.job is None:
                    self.cv.wait()
                (bgr, ts), self.job = self.job, None
            t = time.perf_counter()
            try:
                raw = self.det.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts)
            except Exception as e:  # noqa: BLE001
                print("[hands] error:", e)
                continue
            self.ms.add((time.perf_counter() - t) * 1000.0)
            with self.cv:
                self.result = (raw, ts)
                self.last_ts = ts


# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self):
        with open(config.EXPERIMENT_FILE) as f:
            self.exp = json.load(f)
        self.box_marker_ids = {o["marker_id"] for o in self.exp["objects"]}
        self.dims = object_dims(self.exp)
        self.marker_heights = {o["marker_id"]: self.dims[o["id"]][2] for o in self.exp["objects"]}
        hand_h = self.exp.get("box", {}).get("height_mm") or max(d[2] for d in self.dims.values())
        self.aruco = ArucoDetector()
        self.calib = Calibration(self.exp["workspace"], hand_h)
        self.hands = None
        self.mode = "FULL_V0"
        self.mode_reason = ""
        if config.HANDS_ENABLED:
            try:
                from perception.hands import HandDetector, hand_detections
                self.hands = HandDetector()
                self._hand_detections = hand_detections
                self.hand_worker = HandWorker(self.hands)
                self.mode_reason = f"MediaPipe backend: {self.hands.backend}"
            except Exception as e:  # noqa: BLE001
                self.mode, self.mode_reason = "MARKER_ONLY", f"MediaPipe unavailable: {e}"
        else:
            self.mode, self.mode_reason = "MARKER_ONLY", "hands disabled in config"
        if self.mode == "MARKER_ONLY":
            print(f"[WARN] reduced capability — marker-only verification ({self.mode_reason})")
        self.validator = Validator(self.exp)
        self.base_zones = {n: list(r) for n, r in self.exp["zones"].items()}
        self.base_size = base_size(self.exp)
        self.logger = EventLogger(config.LOG_FILE)
        self.commands = deque()
        self.lock = threading.Lock()
        self.state_json = "{}"
        self.state_version = 0
        self.preview = None            # (frame_id, jpeg bytes) — original phone JPEG, no re-encode
        self.last_frame_mono = None
        self.frame_idx = 0
        self.proc_times = deque(maxlen=60)
        self.lat = Ema()
        self.lat_window = deque(maxlen=300)
        self.stage = {k: Ema() for k in ("decode", "aruco", "hands", "logic", "total")}
        self.sys = SysStats()
        self.clock_sync_err_ms = None
        self.last_raw_hands = []
        self.last_detections = {}
        self.message = ""
        self._fresh_session("startup")

    def _fresh_session(self, why):
        self.boxes = BoxTracker(self.exp["objects"], self.dims)
        self.hand_tracker = HandTracker()
        self.history = PairHistory()
        self.octar = Octar([o["id"] for o in self.exp["objects"]], marker_only=self.mode == "MARKER_ONLY")
        self.world = WorldState(self.exp)
        self.validator.reset()
        self.logger.new_session({"reason": why, "experiment": self.exp["name"], "mode": self.mode,
                                 "mode_reason": self.mode_reason, "timestamp_ms": int(mono_ms())})

    # ---- commands (executed on the processing thread) ----------------------
    def _run_commands(self):
        while self.commands:
            cmd = self.commands.popleft()
            if cmd == "start":
                ok, msg = self.validator.start(self.world)
                self.message = msg if ok else f"cannot start: {msg}"
            elif cmd == "pause":
                self.validator.pause()
                self.message = "paused"
            elif cmd == "resume":
                self.validator.resume()
                self.message = "resumed"
            elif cmd == "reset":
                self._fresh_session("reset")
                self.message = "reset"
            elif cmd == "recalibrate":
                self.calib.invalidate()
                self.message = "recalibrating — keep all four corner markers visible"
            else:
                continue
            self.logger.log({"type": "control", "command": cmd, "result": self.message,
                             "timestamp_ms": int(mono_ms())})

    def _apply_rectangle(self):
        """Fit the zones to the measured rectangle (updated in place: shared with WorldState)."""
        size = self.calib.size_mm
        if size is None:
            return
        self.exp["zones"].update(scale_zones(self.base_zones, self.base_size, size))
        self.validator.layout_problem = None
        if layout_errors(self.exp):
            need = min_rectangle(self.exp, self.base_zones, self.base_size)
            self.validator.layout_problem = (
                f"rectangle {size[0]:.0f} × {size[1]:.0f} mm is too small for the boxes — "
                f"it needs about {need[0]:.0f} × {need[1]:.0f} mm or more")

    # ---- per frame ---------------------------------------------------------
    def process(self, item):
        frame_id, capture_ts, recv_wall, jpeg = item
        t0 = time.perf_counter()
        now = mono_ms()
        self._run_commands()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        t1 = time.perf_counter()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        det = self.aruco.detect(gray)
        self.last_detections = det
        if self.calib.update(det, now, (w, h), gray):
            self._apply_rectangle()
            self.logger.log({"type": "calibration", **self.calib.to_dict(), "timestamp_ms": int(now)})
        was_valid = getattr(self, "_calib_was_valid", False)
        if was_valid and not self.calib.valid:
            self.logger.log({"type": "calibration", **self.calib.to_dict(), "timestamp_ms": int(now)})
        self._calib_was_valid = self.calib.valid
        self.boxes.update(box_observations(det, self.box_marker_ids, self.calib, self.marker_heights), now)
        t2 = time.perf_counter()
        if self.hands is not None:
            if self.frame_idx % config.HANDS_EVERY_N_FRAMES == 0:
                self.hand_worker.submit(bgr, now)
            res = self.hand_worker.take_result()
            if res is not None:
                raw, ts = res
                self.last_raw_hands = raw
                self.hand_tracker.update(self._hand_detections(raw, self.calib), ts)
            elif self.hand_worker.last_ts is not None and now - self.hand_worker.last_ts > 600:
                self.last_raw_hands = []
                self.hand_tracker.update([], now)   # worker stalled: expire stale hands
        t3 = time.perf_counter()
        vis_hands = self.hand_tracker.visible_hands()
        feats = compute_features(vis_hands, self.boxes.tracks, self.history, now)
        events = self.octar.update(self.boxes.tracks, vis_hands, feats, now)
        self.world.update(self.boxes.tracks, vis_hands, self.octar.snapshot(), now,
                          self.calib.valid, now)
        vevents = self.validator.update(self.world, events, now)
        done_wall = wall_ms()
        for e in events + vevents:
            e.setdefault("frame_id", frame_id)
            if e.get("type") in ("error", "uncertainty", "recovery"):
                e["capture_ts_ms"] = round(capture_ts, 1)
                e["detect_latency_ms"] = round(done_wall - capture_ts, 1)
            self.logger.log(e)
        t4 = time.perf_counter()

        self.frame_idx += 1
        self.last_frame_mono = now
        self.proc_times.append(now)
        lat = done_wall - capture_ts
        self.lat.add(lat)
        self.lat_window.append(lat)
        for k, v in (("decode", t1 - t0), ("aruco", t2 - t1), ("hands", t3 - t2),
                     ("logic", t4 - t3), ("total", t4 - t0)):
            self.stage[k].add(v * 1000.0)
        self._publish(frame_id, jpeg, (w, h), feats, now)

    def idle_tick(self):
        """No frame arrived: keep validator alive so it reports NO_FRAMES."""
        now = mono_ms()
        self._run_commands()
        self.world.update(self.boxes.tracks, [], self.octar.snapshot(), now, self.calib.valid,
                          self.last_frame_mono)
        for e in self.validator.update(self.world, [], now):
            self.logger.log(e)
        self._publish(None, None, None, {}, now)

    # ---- dashboard state --------------------------------------------------
    def _fps(self):
        t = list(self.proc_times)
        return 0.0 if len(t) < 2 or t[-1] == t[0] else (len(t) - 1) * 1000.0 / (t[-1] - t[0])

    def stats(self):
        lw = sorted(self.lat_window)
        p95 = lw[int(0.95 * (len(lw) - 1))] if lw else None
        return {
            "receive_fps": round(SLOT.fps(), 1),
            "perception_fps": round(self._fps(), 1),
            "frames_received": SLOT.received,
            "frames_processed": self.frame_idx,
            "frames_dropped": SLOT.dropped,
            "latency_ms": None if self.lat.v is None else round(self.lat.v, 1),
            "latency_p95_ms": None if p95 is None else round(p95, 1),
            "clock_sync_err_ms": self.clock_sync_err_ms,
            "stage_ms": {k: None if e.v is None else round(e.v, 1) for k, e in self.stage.items()},
            "hands_worker_ms": None if self.hands is None or self.hand_worker.ms.v is None
            else round(self.hand_worker.ms.v, 1),
            "log_dropped": self.logger.dropped,
            **self.sys.sample(),
        }

    def _overlays(self, size):
        ov = {"size": size, "markers": [], "hands": [], "zones": [], "footprints": []}
        for mid, c in self.last_detections.items():
            ov["markers"].append({"id": mid, "corners": np.round(c, 1).tolist()})
        for pts, label, score in self.last_raw_hands:
            ov["hands"].append({"label": label, "score": round(score, 2), "pts": np.round(pts, 1).tolist()})
        if self.calib.valid:
            for name, (x0, y0, x1, y1) in self.exp["zones"].items():
                poly = self.calib.ws_to_img([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
                ov["zones"].append({"name": name, "poly": np.round(poly, 1).tolist()})
            for b in self.boxes.tracks.values():
                if b.footprint is not None:
                    poly = self.calib.ws_to_img(b.footprint)
                    top = self.calib.ws_to_img(b.footprint, self.dims[b.id][2])
                    ov["footprints"].append({"id": b.id, "visible": b.visible,
                                             "poly": np.round(poly, 1).tolist(),
                                             "top": np.round(top, 1).tolist()})
        return ov

    def _publish(self, frame_id, jpeg, size, feats, now):
        octar = self.octar.snapshot()
        boxes = []
        for bid, b in self.boxes.tracks.items():
            o = self.world.objects.get(bid, {})
            d = b.to_dict(now)
            px = None
            if b.visible and b.img_corners:
                c = np.asarray(b.img_corners, dtype=np.float32)
                px = round(float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))), 1)
            d.update({"marker_px": px, "zone": o.get("zone"), "held_by": octar[bid]["held_by"],
                      "action": octar[bid]["label"], "action_hand": octar[bid]["hand"],
                      "event_id": octar[bid]["event_id"]})
            boxes.append(d)
        state = {
            "type": "state",
            "frame_id": frame_id,
            "mode": self.mode, "mode_reason": self.mode_reason,
            "experiment": self.exp["name"],
            "zones": self.exp["zones"],
            "calibration": self.calib.to_dict(),
            "procedure": self.validator.snapshot(),
            "boxes": boxes,
            "hands": [h.to_dict(now) for h in self.hand_tracker.tracks.values()],
            "events": self.logger.recent_events(25),
            "stats": self.stats(),
            "message": self.message,
        }
        if size is not None:
            state["overlays"] = self._overlays(size)
        with self.lock:
            if "overlays" not in state and hasattr(self, "_last_overlays"):
                state["overlays"] = self._last_overlays
            self._last_overlays = state.get("overlays")
            self.state_json = json.dumps(state, default=str)
            self.state_version += 1
            if jpeg is not None:
                self.preview = (frame_id, jpeg)


SLOT = FrameSlot()
PIPE = Pipeline()


def processing_loop():
    while True:
        item = SLOT.take(timeout=0.5)
        try:
            if item is None:
                PIPE.idle_tick()
            else:
                PIPE.process(item)
        except Exception as e:  # noqa: BLE001 — never let the loop die mid-demo
            import traceback
            traceback.print_exc()
            PIPE.logger.log({"type": "internal_error", "error": repr(e), "timestamp_ms": int(mono_ms())})


threading.Thread(target=processing_loop, daemon=True, name="processing").start()

# ---------------------------------------------------------------------------
app = FastAPI(title="ProofStep Executor V0")
STATIC = config.ROOT / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return RedirectResponse("/dashboard")


@app.get("/camera")
def camera_page():
    return FileResponse(STATIC / "camera.html")


@app.get("/dashboard")
def dashboard_page():
    return FileResponse(STATIC / "dashboard.html")


@app.get("/api/stats")
def api_stats():
    with PIPE.lock:
        st = json.loads(PIPE.state_json)
    return JSONResponse({"stats": PIPE.stats(), "status": st.get("procedure", {}).get("status"),
                         "mode": PIPE.mode})


@app.get("/api/log")
def api_log():
    return FileResponse(config.LOG_FILE, media_type="application/x-ndjson", filename="events.jsonl")


@app.websocket("/ws/camera")
async def ws_camera(ws: WebSocket):
    await ws.accept()
    hdr = config.FRAME_HEADER_BYTES
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                data = msg["bytes"]
                if len(data) <= hdr:
                    continue
                frame_id, capture_ts = struct.unpack("<Id", data[:hdr])
                SLOT.put((frame_id, capture_ts, wall_ms(), data[hdr:]))
            elif msg.get("text"):
                m = json.loads(msg["text"])
                if m.get("type") == "sync":
                    await ws.send_text(json.dumps({"type": "sync", "t0": m["t0"], "ts": wall_ms()}))
                elif m.get("type") == "sync_result" and m.get("rtt") is not None:
                    PIPE.clock_sync_err_ms = round(m.get("rtt", 0) / 2.0, 1)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()

    async def sender():
        last_v, last_preview, last_p = -1, None, 0.0
        while True:
            with PIPE.lock:
                v, s, pv = PIPE.state_version, PIPE.state_json, PIPE.preview
            if v != last_v:
                await ws.send_text(s)
                last_v = v
            t = time.monotonic()
            if pv is not None and pv[0] != last_preview and t - last_p >= 1.0 / config.DASHBOARD_PREVIEW_HZ:
                await ws.send_bytes(struct.pack("<I", pv[0]) + pv[1])
                last_preview, last_p = pv[0], t
            await asyncio.sleep(1.0 / config.DASHBOARD_STATE_HZ)

    async def receiver():
        while True:
            m = json.loads(await ws.receive_text())
            if m.get("cmd") in ("start", "pause", "resume", "reset", "recalibrate"):
                PIPE.commands.append(m["cmd"])

    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    except Exception:  # noqa: BLE001
        pass
    finally:
        for t in tasks:
            t.cancel()


if __name__ == "__main__":
    import uvicorn
    ssl = {}
    if config.CERT_FILE.exists() and "--http" not in sys.argv:
        ssl = {"ssl_certfile": str(config.CERT_FILE), "ssl_keyfile": str(config.KEY_FILE)}
    else:
        print("[WARN] serving plain HTTP — phone camera needs HTTPS (run tools/make_cert.sh)")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning", ws_max_size=4 * 1024 * 1024, **ssl)
