"""Synthetic workspace simulator: scripted box/hand trajectories in workspace mm fed
through tracking -> features -> OCTAR -> world state -> validator (no camera, no OpenCV)."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

LIVE_EXPERIMENT = config.EXPERIMENT_FILE                                   # what the board really runs
config.EXPERIMENT_FILE = Path(__file__).with_name("experiment_test.json")  # fixed layout for tests
from executor.experiment import object_dims  # noqa: E402
from executor.octar import Octar  # noqa: E402
from executor.validator import Validator  # noqa: E402
from executor.world_state import WorldState  # noqa: E402
from perception.features import PairHistory, compute_features  # noqa: E402
from perception.tracking import BoxTracker, HandTracker  # noqa: E402

DT = 66  # ms  (~15 FPS)
SOURCE_POS = {"A": (100, 60), "B": (100, 150), "C": (100, 240)}
ZONE_CENTRE = {"zone_1": (375, 60), "zone_2": (375, 150), "zone_3": (375, 240), "source": None}
HOME = (240, 400)  # hand rest position, off the mat


class Sim:
    def __init__(self, marker_only=False, exp=None):
        self.exp = exp or json.loads(config.EXPERIMENT_FILE.read_text())
        self.mid = {o["id"]: o["marker_id"] for o in self.exp["objects"]}
        self.boxes = BoxTracker(self.exp["objects"], object_dims(self.exp))
        self.hands = HandTracker()
        self.hist = PairHistory()
        self.octar = Octar(list(self.mid), marker_only=marker_only)
        self.world = WorldState(self.exp)
        self.val = Validator(self.exp)
        self.marker_only = marker_only
        self.t = 0
        self.box_pos = dict(SOURCE_POS)
        self.hidden = set()
        self.hand = {"palm": HOME, "open": 1.9, "visible": True}
        self.events = []

    # ---- core tick --------------------------------------------------------
    def tick(self):
        self.t += DT
        obs = {self.mid[b]: {"pos": p, "angle": 0.0} for b, p in self.box_pos.items() if b not in self.hidden}
        self.boxes.update(obs, self.t)
        dets = []
        if self.hand["visible"] and not self.marker_only:
            px, py = self.hand["palm"]
            g = self.hand.get("grip")
            if g:  # fingertips touching the ends of the gripped box
                bx, by = self.box_pos[g]
                hl = self.boxes.tracks[g].length / 2 + 2
                tips = [(bx - hl, by), (bx + hl, by), (bx + hl, by + 5), (bx + hl - 12, by + 20), (bx + hl - 22, by + 25)]
            else:
                tips = [(px - 30, py - 40), (px, py - 60), (px + 15, py - 60), (px + 30, py - 55), (px + 40, py - 45)]
            dets.append({"palm": (px, py), "tips": tips, "openness": self.hand["open"],
                         "label": "Right", "score": 0.95})
        self.hands.update(dets, self.t)
        vis = self.hands.visible_hands()
        feats = compute_features(vis, self.boxes.tracks, self.hist, self.t)
        ev = self.octar.update(self.boxes.tracks, vis, feats, self.t)
        self.world.update(self.boxes.tracks, vis, self.octar.snapshot(), self.t, True, self.t)
        ev += self.val.update(self.world, ev, self.t)
        self.events += ev
        return ev

    def wait(self, ms):
        for _ in range(int(ms / DT)):
            self.tick()

    def _glide(self, target, speed, carry=None):
        """Move the hand (and optionally a gripped box) toward target at speed mm/s."""
        while True:
            px, py = self.hand["palm"]
            dx, dy = target[0] - px, target[1] - py
            d = math.hypot(dx, dy)
            step = speed * DT / 1000.0
            if d <= step:
                self.hand["palm"] = target
            else:
                self.hand["palm"] = (px + dx / d * step, py + dy / d * step)
            if carry:
                self.box_pos[carry] = self.hand["palm"]
            self.tick()
            if d <= step:
                return

    # ---- scripted actions ----------------------------------------------------
    def start(self):
        self.wait(700)
        ok, msg = self.val.start(self.world)
        assert ok, msg
        self.tick()

    def transfer(self, box, zone=None, to=None, speed=200, release=True):
        target = to if to is not None else ZONE_CENTRE[zone]
        self._glide(self.box_pos[box], 300)          # reach
        self.hand["open"], self.hand["grip"] = 1.1, box  # grasp
        self.wait(300)
        self._glide(target, speed, carry=box)        # move under control
        self.wait(300)                               # hold still
        if release:
            self.release(box)

    def release(self, box):
        self.hand["open"], self.hand["grip"] = 1.9, None
        self._glide((self.box_pos[box][0], self.box_pos[box][1] + 160), 250)
        self._glide(HOME, 400)
        self.wait(900)

    def codes(self, kind=None):
        return [e.get("code") for e in self.events if kind is None or e.get("type") == kind]

    def actions(self, box):
        return [(e["action"], e["status"]) for e in self.events if e.get("type") == "action" and e["object_id"] == box]
