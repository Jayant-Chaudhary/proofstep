"""ArUco detection: grayscale -> marker IDs + corners, and conversion of box-top markers
into workspace observations (position, orientation)."""
import math

import cv2
import numpy as np

import config


class ArucoDetector:
    def __init__(self):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)

    def detect(self, gray):
        """Returns {marker_id: corners (4x2 float32, image px)}."""
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                out[int(i)] = c.reshape(4, 2)
        return out


def box_observations(detections, box_marker_ids, calib, marker_heights=None):
    """Map box-top markers to workspace mm. Orientation from the marker's top edge
    (marker is assumed stuck on the box top with its x-axis along the box long side).
    marker_heights: {marker_id: box height mm} so boxes of different heights map correctly."""
    obs = {}
    if not calib.valid:
        return obs
    for mid, c in detections.items():
        if mid not in box_marker_ids:
            continue
        ws = calib.img_to_ws(c, elevated=True, height_mm=(marker_heights or {}).get(mid))
        centre = ws.mean(axis=0)
        v = ws[1] - ws[0]
        obs[mid] = {"pos": (float(centre[0]), float(centre[1])),
                    "angle": math.atan2(float(v[1]), float(v[0])),
                    "img_corners": np.round(c, 1).tolist()}
    return obs
