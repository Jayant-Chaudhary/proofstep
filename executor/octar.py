"""OCTAR V0: rule-based fine action recognition (spec §05).

Labels: IDLE, REACH, GRASP, MOVE, HOLD, RELEASE, UNKNOWN.
Events: START / ONGOING / COMPLETED / INTERRUPTED, one event_id per continuing action.
IS_HELD (held_by) is a latch maintained independently of the current label: it is set
only on corroborated control (proximity + correlated hand/box motion) and cleared only on
release evidence (box stationary while hand separated). Evidence loss never completes an
action; it interrupts it and the label becomes UNKNOWN (abstain)."""
import math

import config

IDLE, REACH, GRASP, MOVE, HOLD, RELEASE, UNKNOWN = (
    "IDLE", "REACH", "GRASP", "MOVE", "HOLD", "RELEASE", "UNKNOWN")


def carried_from(joint, since):
    """Box position where the hand began carrying it, or None. The hand must have stayed at the
    box in every sample while both moved by the same amount (time-aligned samples)."""
    start = None
    if not joint:
        return None
    _, palm1, box1, _ = joint[-1]
    for t, palm, box, tip_dist in reversed(joint):
        if tip_dist >= config.NEAR_MM or t <= since:
            break
        db = (box1[0] - box[0], box1[1] - box[1])
        dh = (palm1[0] - palm[0], palm1[1] - palm[1])
        moved = math.hypot(*db)
        if moved >= config.CARRY_MIN_MM and \
                math.hypot(dh[0] - db[0], dh[1] - db[1]) <= config.CARRY_TOL * moved:
            start = box
    return start


class _BoxState:
    def __init__(self):
        self.label = IDLE
        self.hand = None
        self.event_id = None
        self.last_emit = 0
        self.held_by = None
        self.held_since = None
        self.grasp_pos = None        # box position where the current hold began
        self.released_at = -1        # evidence before this belongs to an earlier hold
        self.lost_since = None
        self.timers = {}

    def sustained(self, name, cond, now, need=config.CONFIRM_MS):
        """True once `cond` has held continuously for `need` ms."""
        if not cond:
            self.timers.pop(name, None)
            return False
        start = self.timers.setdefault(name, now)
        return now - start >= need


class Octar:
    def __init__(self, box_ids, marker_only=False):
        self.state = {b: _BoxState() for b in box_ids}
        self.next_event_id = 1
        # Documented fallback (spec §04/§09): without hand recognition, control is inferred
        # from marker motion alone. Reduced capability; all such evidence is INFERRED.
        self.marker_only = marker_only

    def reset(self):
        self.__init__(list(self.state), self.marker_only)

    # ---- event helpers ----------------------------------------------------
    def _event(self, st, box_id, action, status, now, quality, hand=None):
        return {"type": "action", "event_id": st.event_id, "hand_id": hand or st.hand or "unknown",
                "object_id": box_id, "action": action, "status": status,
                "timestamp_ms": int(now), "evidence_quality": quality}

    def _set_label(self, st, box_id, new, hand, now, quality, out):
        if new == st.label:
            if new != IDLE and now - st.last_emit >= config.ONGOING_EVERY_MS:
                out.append(self._event(st, box_id, new, "ONGOING", now, quality))
                st.last_emit = now
            if hand:
                st.hand = hand
            return
        if st.label != IDLE:
            interrupted = new == UNKNOWN or (st.label in (REACH, GRASP) and new == IDLE)
            out.append(self._event(st, box_id, st.label,
                                   "INTERRUPTED" if interrupted else "COMPLETED", now, quality))
        st.label, st.hand = new, hand
        if new != IDLE:
            st.event_id = self.next_event_id
            self.next_event_id += 1
            out.append(self._event(st, box_id, new, "START", now,
                                   "INSUFFICIENT" if new == UNKNOWN else quality))
            st.last_emit = now
        else:
            st.event_id = None

    def _instant(self, st, box_id, action, hand, now, quality, out):
        """Emit a START+COMPLETED pair for an instantaneous action (RELEASE)."""
        self._set_label(st, box_id, action, hand, now, quality, out)
        out.append(self._event(st, box_id, action, "COMPLETED", now, quality))
        st.label, st.event_id = IDLE, None

    # ---- main update --------------------------------------------------------
    def update(self, boxes, hands, feats, now):
        """boxes: {id: BoxTrack}; hands: visible HandTracks; feats: pair features.
        Returns list of events."""
        out = []
        hand_ids = {h.id for h in hands}
        # each hand REACHes at most its nearest box
        nearest_box = {}
        for (hid, bid), f in feats.items():
            if hid not in nearest_box or f["tip_dist"] < feats[(hid, nearest_box[hid])]["tip_dist"]:
                nearest_box[hid] = bid

        for bid, b in boxes.items():
            st = self.state[bid]
            pf = {hid: f for (hid, b2), f in feats.items() if b2 == bid}
            if self.marker_only:
                self._update_marker_only(st, bid, b, now, out)
            elif st.held_by is not None:
                self._update_held(st, bid, b, pf, hand_ids, now, out)
            else:
                self._update_free(st, bid, b, pf, nearest_box, now, out)
        return out

    def _update_held(self, st, bid, b, pf, hand_ids, now, out):
        h = st.held_by
        hf = pf.get(h)
        if hf is None and b.visible:
            # held hand lost; adopt a hand that is clearly moving the box with it
            for hid, f in pf.items():
                if st.sustained(f"adopt_{hid}", f["tip_dist"] < config.NEAR_MM and
                                f["motion_corr"] > config.CORR_MIN and b.speed > config.MOVE_SPEED, now):
                    st.held_by, hf, h = hid, f, hid
                    out.append({"type": "control_transfer", "object_id": bid, "hand_id": hid,
                                "timestamp_ms": int(now)})
                    break
        near_any = any(f["tip_dist"] < config.RELEASE_MM for f in pf.values())

        if not b.visible or hf is None:
            st.lost_since = st.lost_since or now
            # release inferred: box seen stationary with no hand near it
            if b.visible and b.stationary_ms(now) >= config.STATIONARY_MS and \
                    st.sustained("sep_inf", not near_any, now):
                self._release(st, bid, h, now, "INFERRED", out)
                return
            if now - st.lost_since > config.LOSS_TOL_MS:
                self._set_label(st, bid, UNKNOWN, h, now, "INSUFFICIENT", out)
            return  # within tolerance: keep label, no new evidence
        st.lost_since = None

        separated = hf["tip_dist"] > config.RELEASE_MM
        if b.stationary_ms(now) >= config.STATIONARY_MS and st.sustained("sep", separated, now):
            self._release(st, bid, h, now, "OBSERVED", out)
            return
        if b.speed > config.MOVE_SPEED:
            q = "OBSERVED" if hf["motion_corr"] > config.CORR_MIN else "INFERRED"
            self._set_label(st, bid, MOVE, h, now, q, out)
        elif b.speed < config.STAT_SPEED:
            self._set_label(st, bid, HOLD, h, now, "OBSERVED", out)
        elif st.label == UNKNOWN:
            self._set_label(st, bid, HOLD, h, now, "OBSERVED", out)
        # else: hysteresis band, keep current label

    def _update_marker_only(self, st, bid, b, now, out):
        if not b.visible:
            st.lost_since = st.lost_since or now
            if now - st.lost_since > config.LOSS_TOL_MS and st.label != IDLE:
                self._set_label(st, bid, UNKNOWN, st.held_by, now, "INSUFFICIENT", out)
            return
        st.lost_since = None
        if st.held_by is None:
            if st.sustained("control", b.speed > config.MOVE_SPEED, now):
                st.held_by, st.held_since = "marker_only", now
                st.timers.clear()
                self._set_label(st, bid, MOVE, "marker_only", now, "INFERRED", out)
            elif st.label == UNKNOWN:
                self._set_label(st, bid, IDLE, None, now, "INFERRED", out)
            return
        if b.stationary_ms(now) >= config.STATIONARY_MS:
            self._release(st, bid, st.held_by, now, "INFERRED", out)
        elif b.speed > config.MOVE_SPEED or st.label == UNKNOWN:
            self._set_label(st, bid, MOVE, st.held_by, now, "INFERRED", out)

    def _release(self, st, bid, h, now, quality, out):
        st.held_by = None
        st.held_since = None
        st.grasp_pos = None
        st.released_at = now
        st.timers.clear()
        self._instant(st, bid, RELEASE, h, now, quality, out)

    def _update_free(self, st, bid, b, pf, nearest_box, now, out):
        if not b.visible:
            st.lost_since = st.lost_since or now
            st.timers.clear()
            if now - st.lost_since > config.LOSS_TOL_MS and st.label != IDLE:
                self._set_label(st, bid, UNKNOWN, st.hand, now, "INSUFFICIENT", out)
            return
        st.lost_since = None
        best = min(pf.values(), key=lambda f: f["tip_dist"]) if pf else None
        near = best is not None and best["tip_dist"] < config.NEAR_MM
        bh = best["hand_id"] if best else None

        corr_motion = near and b.speed > config.MOVE_SPEED and \
            best["hand_speed"] > 0.5 * config.MOVE_SPEED and best["motion_corr"] > config.CORR_MIN
        origin = carried_from(best["joint"], st.released_at) if near else None
        if st.sustained("control", corr_motion, now) or origin:
            # established control: GRASP corroborated by correlated motion
            st.grasp_pos = origin or b.pos
            if st.label != GRASP:
                self._set_label(st, bid, GRASP, bh, now, "OBSERVED", out)
            st.held_by, st.held_since = bh, now
            st.timers.clear()
            out.append({"type": "control", "object_id": bid, "hand_id": bh, "timestamp_ms": int(now)})
            self._set_label(st, bid, MOVE, bh, now, "OBSERVED", out)
            return

        grasp_like = near and ((best["openness"] is not None and best["openness"] < config.GRASP_OPENNESS)
                               or best["tip_dist"] <= 5)
        unexplained = b.speed > config.MOVE_SPEED and not near
        if st.sustained("grasp", grasp_like, now):
            self._set_label(st, bid, GRASP, bh, now, "INFERRED", out)  # uncorroborated
        elif st.sustained("unexplained", unexplained, now):
            self._set_label(st, bid, UNKNOWN, None, now, "INSUFFICIENT", out)
        elif best and nearest_box.get(bh) == bid and st.sustained(
                "reach", near or (best["tip_dist"] < config.REACH_MM and
                                  best["approach_rate"] < -config.REACH_RATE), now):
            if st.label not in (GRASP,) or not near:
                self._set_label(st, bid, REACH, bh, now, "OBSERVED", out)
        elif not near and not grasp_like and not unexplained and \
                (best is None or best["tip_dist"] >= config.REACH_MM or best["approach_rate"] >= 0):
            self._set_label(st, bid, IDLE, None, now, "OBSERVED", out)

    # ---- state for world/dashboard ----------------------------------------
    def snapshot(self):
        return {b: {"label": s.label, "held_by": s.held_by, "event_id": s.event_id, "hand": s.hand,
                    "grasp_pos": s.grasp_pos}
                for b, s in self.state.items()}
