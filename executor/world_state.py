"""World state: observed predicates only (spec §07). The validator owns procedure
expectations; this module just answers 'where is each box, is it visible/held/still'."""
import config
from perception.geometry import poly_in_rect, poly_overlaps_rect


class WorldState:
    def __init__(self, experiment):
        self.zones = experiment["zones"]
        self.objects = {}
        self.hands = {}
        self.calibration_valid = False
        self.last_frame_ms = None
        self.now = 0

    def zone_of(self, fp):
        """Zone fully containing the footprint (within tolerance), else None."""
        if fp is None:
            return None
        for name, rect in self.zones.items():
            if poly_in_rect(fp, rect, config.ZONE_TOL_MM):
                return name
        return None

    def still_in(self, bid, zone):
        """Looser check for a box already verified in `zone`, so jitter at the edge is ignored."""
        fp = self.objects[bid]["footprint"]
        return fp is not None and poly_in_rect(fp, self.zones[zone], config.ZONE_KEEP_TOL_MM)

    def overlapping_zones(self, fp):
        if fp is None:
            return []
        return [n for n, r in self.zones.items() if poly_overlaps_rect(fp, r)]

    def update(self, boxes, hands, octar_snapshot, now, calibration_valid, last_frame_ms):
        self.now = now
        self.calibration_valid = calibration_valid
        self.last_frame_ms = last_frame_ms
        for bid, b in boxes.items():
            o = self.objects.setdefault(bid, {})
            oc = octar_snapshot[bid]
            o.update({
                "id": bid,
                "position": b.pos,
                "velocity": b.vel,
                "speed": b.speed,
                "footprint": b.footprint,
                "visible": b.visible,
                "ever_seen": b.ever_seen,
                "last_seen": b.last_seen_ms,
                "age_ms": b.observation_age(now),
                "stationary_ms": b.stationary_ms(now),
                "zone": self.zone_of(b.footprint) if b.footprint else None,
                "overlaps": self.overlapping_zones(b.footprint),
                "held_by": oc["held_by"],
                "label": oc["label"],
                "grasp_pos": oc.get("grasp_pos"),
            })
        self.hands = {}
        for h in hands:
            held = [bid for bid, oc in octar_snapshot.items() if oc["held_by"] == h.id]
            self.hands[h.id] = {"id": h.id, "position": h.palm, "visible": h.visible,
                                "held_object": held[0] if held else None}

    def fresh(self, bid):
        """Valid current observation of a box."""
        o = self.objects.get(bid)
        return bool(o and o["visible"] and o["age_ms"] is not None and o["age_ms"] <= config.LOSS_TOL_MS)

    def settled(self, bid):
        """Visible, fresh, not held, stationary for the confirmation window."""
        o = self.objects.get(bid)
        return bool(self.fresh(bid) and o["held_by"] is None and o["stationary_ms"] >= config.STATIONARY_MS)
