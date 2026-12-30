"""Workspace calibration from the four fixed corner ArUco markers (IDs 0-3).

Uses all 16 marker corners (marker size + centre positions known) to fit an image->table
homography, checks RMS reprojection error, and invalidates when the camera moves.
Box-top markers sit above the table plane; their image points are first scaled toward the
image centre by (1 - box_height / camera_height) — a pinhole approximation for a roughly
perpendicular camera.
With workspace.auto_size the rectangle is measured instead of configured (see auto_fit). Treat resulting footprints as approximate (no 3D contact claims)."""
import numpy as np
import cv2

import config


def _centre(c):
    """Marker centre = intersection of its diagonals (exact under perspective)."""
    p = np.hstack([np.asarray(c, float).reshape(4, 2), np.ones((4, 1))])
    x = np.cross(np.cross(p[0], p[2]), np.cross(p[1], p[3]))
    return x[:2] / x[2]


def auto_fit(seen, marker_mm, size=None):
    """Measure the corner rectangle from the known marker size. Returns (H, (w, h), rms_mm).

    The four centres give a homography to a unit square. Real marker sides are marker_mm long,
    so (w*du)^2 + (h*dv)^2 = marker_mm^2 for every side, which is linear in w^2 and h^2.
    Marker rotation does not matter; IDs must run around the rectangle in order 0-1-2-3
    (either direction). Raises ValueError with a user-facing reason."""
    centres = np.array([_centre(seen[m]) for m in range(4)], dtype=np.float32)
    if not cv2.isContourConvex(centres.reshape(-1, 1, 2)):
        raise ValueError("corner markers are out of order — go around the rectangle 0, 1, 2, 3")
    unit = cv2.getPerspectiveTransform(centres, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32))
    sq = [cv2.perspectiveTransform(np.asarray(seen[m], np.float32).reshape(-1, 1, 2), unit).reshape(4, 2)
          for m in range(4)]
    if size is None:
        a, b = [], []
        for q in sq:
            for i, j, k in ((0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, 2), (1, 3, 2)):
                a.append((q[j] - q[i]) ** 2)
                b.append(k * marker_mm ** 2)
        s = np.linalg.lstsq(np.array(a, float), np.array(b, float), rcond=None)[0]
        if min(s) <= 0:
            raise ValueError("could not measure the rectangle — view it from more directly above")
        size = (float(np.sqrt(s[0])), float(np.sqrt(s[1])))
    # Snap every marker to an ideal square (own rotation), then refit on all 16 corners.
    h = marker_mm / 2.0
    ideal = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    img, ws = [], []
    for m, (q, c) in enumerate(zip(sq, ((0, 0), (1, 0), (1, 1), (0, 1)))):
        c = np.array(c) * size
        u, _, vt = np.linalg.svd(ideal.T @ (q * size - c))
        img.append(np.asarray(seen[m], float).reshape(4, 2))
        ws.append(ideal @ (u @ vt) + c)
    img, ws = np.vstack(img).astype(np.float32), np.vstack(ws).astype(np.float32)
    H, _ = cv2.findHomography(img, ws, 0)
    if H is None:
        raise ValueError("homography failed")
    proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, size, float(np.sqrt(np.mean(np.sum((proj - ws) ** 2, axis=1))))


class Calibration:
    def __init__(self, workspace, box_height_mm):
        self.centres = {int(k): tuple(v) for k, v in workspace["corner_markers"].items()}
        self.size = workspace["corner_marker_size_mm"]
        self.cam_h = workspace.get("camera_height_mm", 700)
        self.box_h = box_height_mm
        self.auto = bool(workspace.get("auto_size", False))
        self.size_mm = None           # (width, height) between corner-marker centres
        self.H = None
        self.H_inv = None
        self.valid = False
        self.rms_mm = None
        self.ref_img_centres = {}
        self.stable_since = None
        self.last_reason = "not calibrated"
        self.image_size = None
        self.count = 0

    def _marker_ws_corners(self, mid):
        cx, cy = self.centres[mid]
        h = self.size / 2.0
        # ArUco corner order: TL, TR, BR, BL (marker printed upright, axis-aligned to the mat)
        return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]

    def update(self, corners_by_id, now, image_size, gray=None):
        """corners_by_id: {id: 4x2 array image px}. Returns True if calibration (re)computed."""
        self.image_size = image_size
        seen = {m: c for m, c in corners_by_id.items() if m in self.centres}
        # movement check on visible reference markers (hands may hide some — not an error)
        if self.valid:
            for m, c in seen.items():
                ref = self.ref_img_centres.get(m)
                if ref is not None and np.linalg.norm(c.mean(axis=0) - ref) > config.CALIB_MOVE_PX:
                    self.valid = False
                    self.last_reason = f"corner marker {m} moved — camera moved?"
                    self.stable_since = None
                    break
        if len(seen) < 4:
            self.stable_since = None
            return False
        if self.valid:
            return False
        # need corners stable for a moment before (re)calibrating
        cur = {m: c.mean(axis=0) for m, c in seen.items()}
        if self.stable_since is None or any(
                np.linalg.norm(cur[m] - self._stable_ref[m]) > 3 for m in cur):
            self.stable_since = now
            self._stable_ref = cur
            return False
        if now - self.stable_since < config.CALIB_AUTO_STABLE_MS:
            return False
        if gray is not None:
            # Small markers are detected ~1 px short, which would inflate the measured rectangle
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
            seen = {m: cv2.cornerSubPix(gray, np.array(c, np.float32).reshape(-1, 1, 2), (3, 3),
                                        (-1, -1), crit).reshape(4, 2) for m, c in seen.items()}
        return self.compute(seen)

    def compute(self, seen):
        if self.auto:
            return self._compute_auto(seen)
        img_pts, ws_pts = [], []
        for m, c in seen.items():
            img_pts.extend(c.reshape(4, 2).tolist())
            ws_pts.extend(self._marker_ws_corners(m))
        img = np.array(img_pts, dtype=np.float32)
        ws = np.array(ws_pts, dtype=np.float32)
        H, _ = cv2.findHomography(img, ws, 0)
        if H is None:
            self.last_reason = "homography failed"
            return False
        proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - ws) ** 2, axis=1))))
        if rms > config.CALIB_MAX_REPROJ_MM:
            self.last_reason = f"reprojection error {rms:.1f} mm too high — check marker placement"
            return False
        self.H, self.H_inv = H, np.linalg.inv(H)
        self.rms_mm = rms
        self.valid = True
        self.count += 1
        self.ref_img_centres = {m: c.mean(axis=0) for m, c in seen.items()}
        self.last_reason = f"calibrated (RMS {rms:.2f} mm)"
        return True

    def _compute_auto(self, seen):
        try:
            H, size, err = auto_fit(seen, self.size)
            old = self.size_mm
            if old and all(abs(a - b) <= config.CALIB_AUTO_KEEP_SIZE * b for a, b in zip(size, old)):
                H, size, err = auto_fit(seen, self.size, old)   # camera bump: zones must not drift
        except ValueError as e:
            self.last_reason = str(e)
            return False
        if err > config.CALIB_AUTO_MAX_ERR_MM:
            self.last_reason = (f"corner markers do not form a flat rectangle (error {err:.1f} mm) — "
                                "check they are flat, at right angles and printed at 100%")
            return False
        self.H, self.H_inv = H, np.linalg.inv(H)
        self.rms_mm, self.size_mm, self.valid = err, size, True
        self.count += 1
        self.ref_img_centres = {m: c.mean(axis=0) for m, c in seen.items()}
        self.last_reason = f"calibrated, rectangle {size[0]:.0f} × {size[1]:.0f} mm (RMS {err:.2f} mm)"
        return True

    def invalidate(self, reason="manual recalibration requested"):
        self.valid = False
        self.size_mm = None           # measure the rectangle again
        self.stable_since = None
        self.last_reason = reason

    # ---- mapping ---------------------------------------------------------
    def _elevated(self, pts, height_mm):
        """Correct image points of features at `height_mm` above the table toward the
        principal point (pinhole approximation)."""
        w, h = self.image_size
        c = np.array([w / 2.0, h / 2.0], dtype=np.float32)
        k = 1.0 - height_mm / float(self.cam_h)
        return c + (pts - c) * k

    def img_to_ws(self, pts, elevated=True, height_mm=None):
        """height_mm: height of the observed feature (each box's own top); defaults to
        the standard box height (used for hands, which grip around box-top level)."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if elevated:
            pts = self._elevated(pts, self.box_h if height_mm is None else height_mm)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def ws_to_img(self, pts, height_mm=0.0):
        """Image position of workspace points `height_mm` above the table."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        img = cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)
        if height_mm:
            c = np.array(self.image_size, dtype=np.float32) / 2.0
            img = c + (img - c) / (1.0 - height_mm / float(self.cam_h))
        return img

    def to_dict(self):
        return {"valid": self.valid, "rms_mm": None if self.rms_mm is None else round(self.rms_mm, 2),
                "reason": self.last_reason, "count": self.count,
                "size_mm": None if self.size_mm is None else [round(v, 1) for v in self.size_mm]}
