"""Object and hand tracking in workspace coordinates (pure Python).

Box rules (spec §04): visible marker -> update position/orientation/velocity;
temporary loss -> retain identity/history, geometry uncertain; reappearance ->
re-associate by marker ID and drop the stale position (fresh stationary timer)."""
import math

import config
from perception.geometry import footprint, dist


class BoxTrack:
    def __init__(self, obj_id, marker_id, dims):
        self.id = obj_id
        self.marker_id = marker_id
        self.length, self.width = dims
        self.pos = None
        self.angle = 0.0
        self.vel = (0.0, 0.0)
        self.speed = 0.0
        self.visible = False
        self.ever_seen = False
        self.last_seen_ms = None
        self.stationary_since_ms = None
        self.footprint = None
        self.img_corners = None

    def observation_age(self, now):
        return None if self.last_seen_ms is None else now - self.last_seen_ms

    def stationary_ms(self, now):
        if not self.visible or self.stationary_since_ms is None:
            return 0
        return now - self.stationary_since_ms

    def to_dict(self, now):
        return {
            "id": self.id, "marker_id": self.marker_id,
            "pos": None if self.pos is None else [round(self.pos[0], 1), round(self.pos[1], 1)],
            "angle_deg": round(math.degrees(self.angle), 1),
            "speed": round(self.speed, 1),
            "visible": self.visible,
            "age_ms": self.observation_age(now),
            "stationary_ms": self.stationary_ms(now),
            "footprint": None if self.footprint is None else [[round(x, 1), round(y, 1)] for x, y in self.footprint],
        }


class BoxTracker:
    def __init__(self, objects, dims):
        """dims: {object_id: (length_mm, width_mm[, height_mm])} — boxes may differ in size."""
        self.tracks = {o["id"]: BoxTrack(o["id"], o["marker_id"], dims[o["id"]][:2]) for o in objects}
        self.by_marker = {o["marker_id"]: o["id"] for o in objects}

    def update(self, observations, now):
        """observations: {marker_id: {"pos": (x, y) mm, "angle": rad, "img_corners": [...]}}"""
        a, av = config.POS_EMA_ALPHA, config.VEL_EMA_ALPHA
        for marker_id, obs in observations.items():
            oid = self.by_marker.get(marker_id)
            if oid is None:
                continue
            t = self.tracks[oid]
            raw = obs["pos"]
            reappeared = not t.visible
            if t.pos is None or reappeared:
                # (Re)association by marker ID: discard stale geometry and velocity.
                t.pos = raw
                t.vel = (0.0, 0.0)
                t.speed = 0.0
                t.stationary_since_ms = now
            else:
                dt = max(1e-3, (now - t.last_seen_ms) / 1000.0)
                new = (t.pos[0] + a * (raw[0] - t.pos[0]), t.pos[1] + a * (raw[1] - t.pos[1]))
                inst = ((new[0] - t.pos[0]) / dt, (new[1] - t.pos[1]) / dt)
                t.vel = (t.vel[0] + av * (inst[0] - t.vel[0]), t.vel[1] + av * (inst[1] - t.vel[1]))
                t.speed = math.hypot(*t.vel)
                t.pos = new
                if t.speed > config.STAT_SPEED:
                    t.stationary_since_ms = None
                elif t.stationary_since_ms is None:
                    t.stationary_since_ms = now
            t.angle = obs.get("angle", t.angle)
            t.visible = True
            t.ever_seen = True
            t.last_seen_ms = now
            t.img_corners = obs.get("img_corners")
            t.footprint = footprint(t.pos, t.angle, t.length, t.width)
        for t in self.tracks.values():
            if t.ever_seen and t.last_seen_ms != now:
                t.visible = False
                t.stationary_since_ms = None


class HandTrack:
    def __init__(self, hid):
        self.id = hid
        self.palm = None
        self.tips = []
        self.vel = (0.0, 0.0)
        self.speed = 0.0
        self.openness = None
        self.label = None
        self.score = 0.0
        self.last_seen_ms = None
        self.img_landmarks = None
        self.visible = False

    def to_dict(self, now):
        return {
            "id": self.id, "label": self.label, "score": round(self.score, 2),
            "palm": None if self.palm is None else [round(self.palm[0], 1), round(self.palm[1], 1)],
            "speed": round(self.speed, 1),
            "openness": None if self.openness is None else round(self.openness, 2),
            "visible": self.visible,
        }


class HandTracker:
    """Stable hand IDs: confident handedness gives 'left'/'right'; otherwise nearest
    previous track; ambiguous identity becomes 'unknown_N'."""

    def __init__(self):
        self.tracks = {}

    def update(self, detections, now):
        """detections: list of {"palm": (x,y) mm, "tips": [(x,y)...], "openness": f,
        "label": "Left"/"Right", "score": f, "img_landmarks": [...]}"""
        assigned = {}
        used = set()
        # 1) confident, non-conflicting handedness
        labels = [d["label"].lower() if d.get("score", 0) >= config.HAND_ID_MIN_SCORE else None
                  for d in detections]
        for i, lab in enumerate(labels):
            if lab and labels.count(lab) == 1:
                assigned[i] = lab
                used.add(lab)
        # 2) nearest previous track for the rest
        for i, d in enumerate(detections):
            if i in assigned:
                continue
            best, bd = None, config.HAND_MATCH_MM
            for hid, t in self.tracks.items():
                if hid in used or t.palm is None:
                    continue
                dd = dist(t.palm, d["palm"])
                if dd < bd:
                    best, bd = hid, dd
            if best is None:
                k = 0
                while f"unknown_{k}" in used or f"unknown_{k}" in self.tracks:
                    k += 1
                best = f"unknown_{k}"
            assigned[i] = best
            used.add(best)
        av = config.VEL_EMA_ALPHA
        for i, hid in assigned.items():
            d = detections[i]
            t = self.tracks.get(hid) or HandTrack(hid)
            if t.palm is not None and t.visible and t.last_seen_ms is not None:
                dt = max(1e-3, (now - t.last_seen_ms) / 1000.0)
                inst = ((d["palm"][0] - t.palm[0]) / dt, (d["palm"][1] - t.palm[1]) / dt)
                t.vel = (t.vel[0] + av * (inst[0] - t.vel[0]), t.vel[1] + av * (inst[1] - t.vel[1]))
            else:
                t.vel = (0.0, 0.0)
            t.speed = math.hypot(*t.vel)
            t.palm = d["palm"]
            t.tips = d["tips"]
            t.openness = d.get("openness")
            t.label = d.get("label")
            t.score = d.get("score", 0.0)
            t.img_landmarks = d.get("img_landmarks")
            t.last_seen_ms = now
            t.visible = True
            self.tracks[hid] = t
        for hid in list(self.tracks):
            t = self.tracks[hid]
            if t.last_seen_ms != now:
                t.visible = False
                if now - t.last_seen_ms > config.HAND_EXPIRE_MS:
                    del self.tracks[hid]

    def visible_hands(self):
        return [t for t in self.tracks.values() if t.visible]
