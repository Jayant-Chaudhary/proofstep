"""Auto-sized corner rectangle: rendered markers -> real ArUco detection -> measured size."""
import json
import unittest

import cv2
import numpy as np

from sim import LIVE_EXPERIMENT, Sim
import config
from executor.experiment import base_size, scale_zones
from executor.validator import Validator, layout_errors, min_rectangle
from perception.aruco import ArucoDetector
from perception.calibration import Calibration

D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
WS = {"auto_size": True, "corner_marker_size_mm": 25,
      "corner_markers": {"0": [0, 0], "1": [470, 0], "2": [470, 300], "3": [0, 300]}}


def view(w, h, order=(0, 1, 2, 3), rot=(0, 0, 0, 0), tilt=0.06, width=640):
    """Photo of a w x h mm rectangle, slightly tilted, `order` = IDs at TL, TR, BR, BL."""
    s, pad = 4, 30   # 4 px/mm sheet
    sheet = np.full((int((h + 2 * pad) * s), int((w + 2 * pad) * s)), 230, np.uint8)
    for mid, r, (x, y) in zip(order, rot, ((0, 0), (w, 0), (w, h), (0, h))):
        m = np.rot90(cv2.aruco.generateImageMarker(D, mid, 25 * s), r)
        x0, y0 = int((x + pad - 12.5) * s), int((y + pad - 12.5) * s)
        sheet[y0:y0 + 100, x0:x0 + 100] = m
    H, W = sheet.shape
    k = min(width / W, width * 9 / 16 / H)
    dst = np.float32([[W * tilt, 0], [W * (1 - tilt), H * tilt], [W, H], [0, H * (1 - tilt)]]) * k
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), dst)
    img = cv2.warpPerspective(sheet, M, (width, width * 9 // 16), flags=cv2.INTER_AREA, borderValue=230)
    return cv2.GaussianBlur(img, (3, 3), 0)


def calibrate(img, calib=None):
    c = calib or Calibration(WS, 40)
    det = ArucoDetector().detect(img)
    for t in (0, 500, 1100):
        c.update(det, t, (img.shape[1], img.shape[0]), img)
    return c


class TestAutoSize(unittest.TestCase):
    def test_measures_different_rectangles(self):
        for w, h in ((105, 36), (200, 150), (320, 230), (350, 250), (470, 300), (300, 300)):
            with self.subTest(size=(w, h)):
                c = calibrate(view(w, h))
                self.assertTrue(c.valid, c.last_reason)
                self.assertAlmostEqual(c.size_mm[0], w, delta=0.03 * w + 1)
                self.assertAlmostEqual(c.size_mm[1], h, delta=0.03 * h + 1)

    def test_large_rectangle_at_960(self):
        c = calibrate(view(600, 400, width=960))
        self.assertTrue(c.valid, c.last_reason)
        self.assertAlmostEqual(c.size_mm[0], 600, delta=19)

    def test_rotated_markers_and_reverse_order(self):
        c = calibrate(view(350, 250, order=(1, 0, 3, 2), rot=(1, 2, 3, 0)))
        self.assertTrue(c.valid, c.last_reason)
        self.assertAlmostEqual(c.size_mm[0], 350, delta=12)

    def test_crossed_order_is_explained(self):
        c = calibrate(view(350, 250, order=(0, 2, 1, 3)))
        self.assertFalse(c.valid)
        self.assertIn("out of order", c.last_reason)

    def test_size_kept_after_camera_bump_but_not_after_recalibrate(self):
        c = calibrate(view(350, 250))
        first = c.size_mm
        c.valid = False
        calibrate(view(352, 251, tilt=0.03), c)
        self.assertEqual(c.size_mm, first)
        c.invalidate()
        calibrate(view(470, 300), c)
        self.assertAlmostEqual(c.size_mm[0], 470, delta=15)

    def test_too_small_and_minimum(self):
        e = json.loads(config.EXPERIMENT_FILE.read_text())
        base, zones = base_size(e), dict(e["zones"])
        e["zones"] = scale_zones(zones, base, (105, 36))
        self.assertTrue(layout_errors(e))
        Validator(e)     # auto-size: starts anyway, and reports the problem once measured
        e["zones"] = scale_zones(zones, base, min_rectangle(e, zones, base))
        self.assertEqual(layout_errors(e), [])

    def test_live_config_runs_on_the_real_rectangle(self):
        e = json.loads(LIVE_EXPERIMENT.read_text())
        e["zones"] = scale_zones(e["zones"], base_size(e), (475, 537))
        self.assertEqual(layout_errors(e), [])
        s = Sim(exp=e)
        mid = {n: ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for n, r in e["zones"].items()}
        s.box_pos = {st["object"]: (mid["source"][0], mid[st["destination"]][1]) for st in e["steps"]}
        s.start()
        for st in e["steps"]:
            s.transfer(st["object"], to=mid[st["destination"]])
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)

    def test_top_outline_inverts_height_correction(self):
        c = calibrate(view(350, 250))
        pts = [(50, 50), (200, 120)]
        back = c.img_to_ws(c.ws_to_img(pts, 115), height_mm=115)
        self.assertLess(float(np.abs(back - np.array(pts)).max()), 0.1)

    def test_full_run_on_other_sizes(self):
        for size in ((350, 250), (600, 400)):
            with self.subTest(size=size):
                e = json.loads(config.EXPERIMENT_FILE.read_text())
                e["zones"] = scale_zones(e["zones"], base_size(e), size)
                s = Sim(exp=e)
                mid = {n: ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for n, r in e["zones"].items()}
                s.box_pos = {b: (mid["source"][0], mid[z][1])
                             for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3"))}
                s.start()
                for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3")):
                    s.transfer(b, to=mid[z])
                self.assertEqual(s.val.status, "COMPLETE", s.val.issues)


if __name__ == "__main__":
    unittest.main()
