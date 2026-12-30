"""MediaPipe Hands (up to two hands): 21 landmarks -> palm, fingertips, openness,
handedness. Prefers the Tasks HandLandmarker (VIDEO mode); falls back to the legacy
`mp.solutions.hands` API if the Tasks model/API is unavailable."""
import numpy as np

import config

PALM_IDX = (0, 5, 9, 13, 17)
TIP_IDX = (4, 8, 12, 16, 20)   # thumb, index, middle, ring, pinky


class HandDetector:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        self.backend = None
        self.last_ts = -1
        if config.HAND_MODEL_FILE.exists():
            try:
                vision = mp.tasks.vision
                opts = vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(config.HAND_MODEL_FILE)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=config.MAX_HANDS,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5)
                self.landmarker = vision.HandLandmarker.create_from_options(opts)
                self.backend = "tasks"
            except Exception as e:  # noqa: BLE001
                print(f"[hands] Tasks API unavailable ({e}); trying legacy solutions")
        if self.backend is None:
            self.legacy = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=config.MAX_HANDS,
                model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.backend = "legacy"

    def process(self, rgb, ts_ms):
        """rgb: HxWx3 uint8. Returns list of (landmarks_px Nx2, label, score)."""
        h, w = rgb.shape[:2]
        res = []
        if self.backend == "tasks":
            ts = int(ts_ms)
            if ts <= self.last_ts:
                ts = self.last_ts + 1
            self.last_ts = ts
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            r = self.landmarker.detect_for_video(img, ts)
            for lms, hd in zip(r.hand_landmarks, r.handedness):
                pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
                res.append((pts, hd[0].category_name, float(hd[0].score)))
        else:
            r = self.legacy.process(rgb)
            if r.multi_hand_landmarks:
                for lms, hd in zip(r.multi_hand_landmarks, r.multi_handedness):
                    pts = np.array([[p.x * w, p.y * h] for p in lms.landmark], dtype=np.float32)
                    c = hd.classification[0]
                    res.append((pts, c.label, float(c.score)))
        return res


def openness(pts):
    """Mean fingertip-to-palm distance normalised by hand size (wrist -> middle MCP).
    ~1.8+ open hand, ~1.0 fist. Image space, so independent of calibration."""
    palm = pts[list(PALM_IDX)].mean(axis=0)
    scale = float(np.linalg.norm(pts[9] - pts[0])) or 1.0
    return float(np.mean([np.linalg.norm(pts[i] - palm) for i in TIP_IDX[1:]]) / scale)


def hand_detections(raw, calib):
    """Convert raw MediaPipe output into tracker detections in workspace mm."""
    out = []
    if not calib.valid:
        return out
    for pts, label, score in raw:
        ws = calib.img_to_ws(pts, elevated=True)
        palm = ws[list(PALM_IDX)].mean(axis=0)
        out.append({
            "palm": (float(palm[0]), float(palm[1])),
            "tips": [(float(ws[i][0]), float(ws[i][1])) for i in TIP_IDX],
            "openness": openness(pts),
            "label": label, "score": score,
            "img_landmarks": np.round(pts, 1).tolist(),
        })
    return out

