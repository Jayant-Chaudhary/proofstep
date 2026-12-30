"""Per hand x box pair features (spec §05), computed independently of the procedure.

Hand results arrive at ~4 Hz and describe a frame that is already 200-350 ms old, while box
positions are current. Distances and joint motion are therefore evaluated against where the
box was at the hand's own timestamp; otherwise a normally moved box appears to run away
from the hand holding it."""
from collections import deque

import config
from perception.geometry import point_polygon_dist, cosine


class PairHistory:
    def __init__(self):
        self.samples = {}  # (hand_id, box_id) -> deque[(t, tip_dist)]
        self.box_pos = {}  # box_id -> deque[(t, pos)] of visible observations
        self.joint = {}    # (hand_id, box_id) -> deque[(t, palm, box_pos, tip_dist)]

    def push_box(self, bid, t, pos):
        q = self.box_pos.setdefault(bid, deque())
        q.append((t, pos))
        while t - q[0][0] > 2 * config.CARRY_WINDOW_MS:
            q.popleft()

    def box_at(self, bid, t):
        """Box position at time t (interpolated), or None if it was not observed around t."""
        after = None
        for s in reversed(self.box_pos.get(bid, ())):
            if s[0] > t:
                after = s
                continue
            if s[0] == t:
                return s[1]
            if after is None or after[0] - s[0] > config.ALIGN_GAP_MS:
                return None
            k = (t - s[0]) / (after[0] - s[0])
            return tuple(p + k * (q - p) for p, q in zip(s[1], after[1]))
        return None

    def push_joint(self, key, t, palm, box_pos, tip_dist):
        q = self.joint.setdefault(key, deque())
        if not q or t > q[-1][0]:
            q.append((t, palm, box_pos, tip_dist))
        while t - q[0][0] > config.CARRY_WINDOW_MS:
            q.popleft()

    def push(self, key, t, d):
        q = self.samples.setdefault(key, deque())
        if q and q[-1][0] == t:
            return                      # same hand result seen again on a later frame
        q.append((t, d))
        while q and t - q[0][0] > config.HISTORY_MS:
            q.popleft()

    def approach_rate(self, key):
        """mm/s; negative when the hand closes in on the box."""
        q = self.samples.get(key)
        if not q or len(q) < 2:
            return 0.0
        (t0, d0), (t1, d1) = q[0], q[-1]
        if t1 - t0 < 150:
            return 0.0
        return (d1 - d0) / ((t1 - t0) / 1000.0)

    def prune(self, live_keys, now):
        for k in [k for k, q in self.joint.items() if now - q[-1][0] > config.CARRY_WINDOW_MS]:
            del self.joint[k]
        for k in list(self.samples):
            if k not in live_keys:
                del self.samples[k]


def compute_features(hands, boxes, history, now):
    """hands: visible HandTracks; boxes: BoxTracks. Returns {(hand_id, box_id): feat}."""
    feats = {}
    for b in boxes.values():
        if b.visible and b.pos is not None:
            history.push_box(b.id, now, b.pos)
    for h in hands:
        for b in boxes.values():
            if b.footprint is None or h.palm is None:
                continue
            tips = h.tips[:3] if h.tips else [h.palm]  # thumb, index, middle
            # shift the hand by how far the box has moved since the hand's frame
            then = history.box_at(b.id, h.last_seen_ms)
            dx, dy = (b.pos[0] - then[0], b.pos[1] - then[1]) if then else (0.0, 0.0)
            tip_dist = min(point_polygon_dist((p[0] + dx, p[1] + dy), b.footprint) for p in tips)
            palm_dist = point_polygon_dist((h.palm[0] + dx, h.palm[1] + dy), b.footprint)
            key = (h.id, b.id)
            history.push(key, h.last_seen_ms, tip_dist)
            if then:
                history.push_joint(key, h.last_seen_ms, h.palm, then, tip_dist)
            feats[key] = {
                "hand_id": h.id, "box_id": b.id,
                # spatial
                "tip_dist": tip_dist,
                "palm_dist": palm_dist,
                "openness": h.openness,
                # temporal
                "approach_rate": history.approach_rate(key),
                "hand_speed": h.speed,
                "box_speed": b.speed if b.visible else None,
                "motion_corr": cosine(h.vel, b.vel) if b.visible else 0.0,
                "joint": history.joint.get(key, ()),   # time-aligned (t, palm, box, tip_dist)
                "box_stationary_ms": b.stationary_ms(now),
                # quality
                "box_visible": b.visible,
                "box_age_ms": b.observation_age(now),
                "hand_id_known": not h.id.startswith("unknown"),
            }
    history.prune(set(feats), now)
    return feats
