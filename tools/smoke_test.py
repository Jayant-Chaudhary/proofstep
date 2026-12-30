"""Phase-0 smoke test on the UNO Q: OpenCV ArUco + MediaPipe Hands on ARM, with timings.
Downloads the hand landmarker model if missing. Exit code 0 = full V0 possible."""
import platform
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

ok = True
print("python", sys.version.split()[0], platform.machine())

import numpy as np  # noqa: E402
import cv2  # noqa: E402
print("opencv", cv2.__version__, "aruco:", hasattr(cv2, "aruco"))

d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
canvas = np.full((360, 640), 255, np.uint8)
for i, (x, y) in zip((0, 1, 2, 3, 10, 11, 12), ((20, 20), (560, 20), (560, 280), (20, 280), (200, 150), (300, 150), (400, 150))):
    canvas[y:y + 60, x:x + 60] = cv2.aruco.generateImageMarker(d, i, 60)
det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
t = time.perf_counter()
for _ in range(50):
    corners, ids, _ = det.detectMarkers(canvas)
aruco_ms = (time.perf_counter() - t) * 1000 / 50
found = sorted(ids.flatten().tolist()) if ids is not None else []
print(f"aruco found {found}  {aruco_ms:.1f} ms/frame @640x360")
if found != [0, 1, 2, 3, 10, 11, 12]:
    ok = False
    print("FAIL: ArUco did not find all markers")

_, jpg = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
t = time.perf_counter()
for _ in range(50):
    cv2.imdecode(jpg, cv2.IMREAD_COLOR)
print(f"jpeg decode {(time.perf_counter() - t) * 1000 / 50:.1f} ms/frame")

try:
    import mediapipe as mp
    print("mediapipe", mp.__version__)
    if not config.HAND_MODEL_FILE.exists():
        config.HAND_MODEL_FILE.parent.mkdir(exist_ok=True)
        print("downloading", config.HAND_MODEL_URL)
        urllib.request.urlretrieve(config.HAND_MODEL_URL, config.HAND_MODEL_FILE)
    from perception.hands import HandDetector
    hd = HandDetector()
    print("hand backend:", hd.backend)
    rgb = np.full((360, 640, 3), 128, np.uint8)
    img_path = ROOT / "tools" / "hand_test.jpg"
    if img_path.exists():
        rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(img_path)), (640, 360)), cv2.COLOR_BGR2RGB)
    hd.process(rgb, 0)  # warm-up
    t = time.perf_counter()
    n = 20
    for i in range(n):
        res = hd.process(rgb, (i + 1) * 66)
    print(f"mediapipe hands {(time.perf_counter() - t) * 1000 / n:.1f} ms/frame, hands found: {len(res)}"
          + ("" if img_path.exists() else " (blank image; put a photo at tools/hand_test.jpg to test detection)"))
except Exception as e:  # noqa: BLE001
    ok = False
    print("FAIL: MediaPipe unavailable ->", repr(e))
    print("      fallback: marker-only verification (reduced capability, must be stated)")

print("SMOKE TEST:", "PASS (full V0)" if ok else "FAIL")
sys.exit(0 if ok else 1)
