"""Synthetic camera: renders the workspace mat with ArUco markers, moves boxes through a
scripted scenario and streams frames to /ws/camera exactly like the phone does.
No hands are rendered, so with MediaPipe enabled nothing will latch (expected); this
tool exercises transport, decode, ArUco, calibration, tracking, zones and marker-only mode.

usage: python tools/sim_sender.py [ws(s)://host:port] [scenario] [width]
       scenario: abc | wrong | bfirst    width: 640 (default) | 960 ..."""
import asyncio
import json
import ssl
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
exp = json.loads((ROOT / "experiment.json").read_text())
W = int(sys.argv[3]) if len(sys.argv) > 3 else 640   # send width, like the phone Width field
H = W * 360 // 640
SCALE = W / 640.0                                    # 1 px per mm at 640
OFF = (85 * SCALE, 30 * SCALE)                       # mat offset in px
D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
sys.path.insert(0, str(ROOT))
from executor.experiment import object_dims  # noqa: E402
CAM_H = exp["workspace"]["camera_height_mm"]
DIMS = object_dims(exp)
BOX_MARKER_MM = exp["workspace"].get("box_marker_size_mm", 25)


def to_px(x, y, height=0.0):
    px, py = OFF[0] + x * SCALE, OFF[1] + y * SCALE
    if height:  # perspective: higher points appear further from the image centre
        k = 1.0 / (1.0 - height / CAM_H)
        px, py = W / 2 + (px - W / 2) * k, H / 2 + (py - H / 2) * k
    return px, py


def paste(img, mid, cx, cy, size):
    m = cv2.aruco.generateImageMarker(D, mid, int(size))
    b = max(4, int(6 * SCALE))  # white quiet zone (~6 mm)
    m = cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    s = m.shape[0]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    if 0 <= x0 and 0 <= y0 and x0 + s <= W and y0 + s <= H:
        img[y0:y0 + s, x0:x0 + s] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)


def render(boxes):
    img = np.full((H, W, 3), 210, np.uint8)
    for name, (x0, y0, x1, y1) in exp["zones"].items():
        a, b = to_px(x0, y0), to_px(x1, y1)
        cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (120, 160, 120), 2)
    cs = exp["workspace"]["corner_marker_size_mm"] * SCALE
    for mid, (x, y) in exp["workspace"]["corner_markers"].items():
        paste(img, int(mid), *to_px(x, y), cs)
    for o in exp["objects"]:
        L, Wd, Hb = DIMS[o["id"]]
        x, y = boxes[o["id"]]
        a, b = to_px(x - L / 2, y - Wd / 2, Hb), to_px(x + L / 2, y + Wd / 2, Hb)
        cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (90, 140, 200), -1)
        paste(img, o["marker_id"], *to_px(x, y, Hb), BOX_MARKER_MM * SCALE / (1 - Hb / CAM_H))
    return img


SRC = {"A": (100, 60), "B": (100, 150), "C": (100, 240)}
DST = {"A": (375, 60), "B": (375, 150), "C": (375, 240)}
SCENARIOS = {
    "abc": [("A", DST["A"]), ("B", DST["B"]), ("C", DST["C"])],
    "wrong": [("A", (375, 150)), ("A", DST["A"])],
    "bfirst": [("B", DST["B"]), ("B", SRC["B"]), ("A", DST["A"])],
}


async def main():
    url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8443"
    plan = SCENARIOS[sys.argv[2] if len(sys.argv) > 2 else "abc"]
    ctx = ssl._create_unverified_context() if url.startswith("wss") else None
    boxes = dict(SRC)
    fps, fid = 15, 0
    async with websockets.connect(url + "/ws/camera", ssl=ctx, max_size=None) as ws:
        async def send(n):
            nonlocal fid
            for _ in range(n):
                ok, jpg = cv2.imencode(".jpg", render(boxes), [cv2.IMWRITE_JPEG_QUALITY, 80])
                await ws.send(struct.pack("<Id", fid, time.time() * 1000.0) + jpg.tobytes())
                fid += 1
                await asyncio.sleep(1 / fps)
        print("idle (calibrate) ...")
        await send(40)
        for box, target in plan:
            print(f"move {box} -> {target}")
            start = np.array(boxes[box], float)
            end = np.array(target, float)
            n = 20
            for i in range(1, n + 1):
                boxes[box] = tuple(start + (end - start) * i / n)
                await send(1)
            await send(25)  # settle
        await send(30)
        print("done; frames sent:", fid)


if __name__ == "__main__":
    asyncio.run(main())
