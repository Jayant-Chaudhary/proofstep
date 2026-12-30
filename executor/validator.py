"""Procedure validator (spec §06-§07): startup validation, dependency set, reusable
transfer FSM, step-completion conditions, deviation detection and correction guidance.

Deviations are re-derived from the *current physical state* every tick, so a correction
is simply fixing the physical state; the error clears only after fresh direct evidence
(box visible, released, stationary >= STATIONARY_MS). Perception never pauses; only
procedural advancement does. Completed-step history is preserved (no rollback)."""
import config
from executor.experiment import object_dims, scale_zones

WAITING, GRASPED, IN_TRANSIT, PLACE_CHECK, VERIFIED = (
    "WAITING", "GRASPED", "IN_TRANSIT", "PLACE_CHECK", "VERIFIED")

SETUP, READY, RUNNING, PAUSED, BLOCKED, COMPLETE = (
    "SETUP", "READY", "RUNNING", "PAUSED", "BLOCKED", "COMPLETE")

STICKY = {"DEPENDENCY_VIOLATION", "CONCURRENT_TRANSFER", "WRONG_DESTINATION",
          "PLACEMENT_INCOMPLETE", "COMPLETED_DISPLACED"}


def zone_label(z):
    return {"source": "Source"}.get(z, z.replace("zone_", "Zone ") if z else "no zone")


def layout_errors(exp):
    """Do the boxes fit the zones? Depends on the rectangle size, unlike the other checks."""
    errs = []
    zones, dims = exp.get("zones", {}), object_dims(exp)

    def fits(zone, oid):
        r = zones.get(zone)
        if not r or len(r) != 4:
            return True  # reported elsewhere
        w, h = r[2] - r[0], r[3] - r[1]
        L, W, _ = dims[oid]
        return (w >= L and h >= W) or (w >= W and h >= L)

    for oid in dims:
        if "source" in zones and not fits("source", oid):
            errs.append(f"source zone is smaller than box {oid}'s footprint")
    src = zones.get("source")
    if src and len(src) == 4 and dims:
        # all boxes must start in Source together (rough area check)
        area = sum(L * W for L, W, _ in dims.values())
        if area > (src[2] - src[0]) * (src[3] - src[1]):
            errs.append("source zone too small to hold all boxes")
    for s in exp.get("steps", []):
        if s["object"] in dims and s["destination"] != "source" and not fits(s["destination"], s["object"]):
            errs.append(f"step {s['id']}: {s['destination']} is smaller than box {s['object']}'s footprint")
    return errs


def min_rectangle(exp, base_zones, base):
    """Smallest (width, height) whose zones fit every box lying along the width."""
    dims = object_dims(exp)
    pairs = [("source", o) for o in dims] + [(s["destination"], s["object"]) for s in exp["steps"]]
    w = max(dims[o][0] * base[0] / (base_zones[z][2] - base_zones[z][0]) for z, o in pairs)
    h = max(dims[o][1] * base[1] / (base_zones[z][3] - base_zones[z][1]) for z, o in pairs)
    while layout_errors({**exp, "zones": scale_zones(base_zones, base, (w, h))}):
        w, h = w * 1.02, h * 1.02
    return w, h


def validate_experiment(exp, layout=True):
    errs = layout_errors(exp) if layout else []
    objs = exp.get("objects", [])
    ids = [o["id"] for o in objs]
    markers = [o["marker_id"] for o in objs]
    if len(set(ids)) != len(ids):
        errs.append("duplicate object ids")
    if len(set(markers)) != len(markers):
        errs.append("duplicate marker ids")
    corner_ids = {int(k) for k in exp.get("workspace", {}).get("corner_markers", {})}
    if corner_ids & set(markers):
        errs.append("object marker id collides with a corner reference marker")
    zones = exp.get("zones", {})
    if "source" not in zones:
        errs.append("missing source zone")
    for name, r in zones.items():
        if len(r) != 4 or r[0] >= r[2] or r[1] >= r[3]:
            errs.append(f"zone {name} must be [xmin, ymin, xmax, ymax]")
    dims = object_dims(exp)
    for oid, (L, W, Hb) in dims.items():
        if L <= 0 or W <= 0 or Hb < 0:
            errs.append(f"object {oid}: length/width/height must be positive")

    steps = exp.get("steps", [])
    sids = [s["id"] for s in steps]
    if len(set(sids)) != len(sids):
        errs.append("duplicate step ids")
    step_objs = [s["object"] for s in steps]
    if len(set(step_objs)) != len(step_objs):
        errs.append("V0 supports one transfer step per object")
    for s in steps:
        if s["object"] not in ids:
            errs.append(f"step {s['id']}: unknown object {s['object']}")
        if s["destination"] not in zones or s["destination"] == "source":
            errs.append(f"step {s['id']}: invalid destination {s['destination']}")
        for d in s["depends_on"]:
            if d == s["id"]:
                errs.append(f"step {s['id']}: self-dependency")
            elif d not in sids:
                errs.append(f"step {s['id']}: unknown dependency {d}")
    # cycle detection (DFS)
    graph = {s["id"]: list(s["depends_on"]) for s in steps}
    state = {}

    def visit(n):
        if state.get(n) == 1:
            return True
        if state.get(n) == 2:
            return False
        state[n] = 1
        cyc = any(visit(m) for m in graph.get(n, []) if m in graph)
        state[n] = 2
        return cyc

    if any(visit(n) for n in graph):
        errs.append("dependency cycle")
    return errs


class Validator:
    def __init__(self, experiment):
        # auto-sized rectangle: box fit is checked once the real size has been measured
        auto = experiment.get("workspace", {}).get("auto_size", False)
        errs = validate_experiment(experiment, layout=not auto)
        if errs:
            raise ValueError("invalid experiment: " + "; ".join(errs))
        self.exp = experiment
        self.layout_problem = None    # set when the measured rectangle is too small for the boxes
        self.steps = {s["id"]: s for s in experiment["steps"]}
        self.step_of = {s["object"]: s["id"] for s in experiment["steps"]}
        self.reset()

    def reset(self):
        self.completed_steps = set()
        self.completion_order = []
        self.step_state = {sid: WAITING for sid in self.steps}
        self.active_step = None
        self.observed_transfer = False
        self.release_seen = False
        self.grasp_pos = None
        self.status = SETUP
        self.user_paused = False
        self.started = False
        self.issues = {}          # key -> issue dict (current)
        self.ready_reason = "waiting for observations"

    # ---- helpers ----------------------------------------------------------
    def is_available(self, sid):
        s = self.steps[sid]
        return set(s["depends_on"]).issubset(self.completed_steps) and sid not in self.completed_steps

    def available_steps(self):
        return [sid for sid in self.steps if self.is_available(sid)]

    def _step_name(self, sid):
        s = self.steps[sid]
        return f"step {sid} ({s['object']} → {zone_label(s['destination'])})"

    # ---- control commands ------------------------------------------------
    def start(self, world):
        ok, reason = self._ready(world)
        if not ok:
            return False, reason
        self.started = True
        self.user_paused = False
        return True, "started"

    def pause(self):
        self.user_paused = True

    def resume(self):
        self.user_paused = False

    def _ready(self, world):
        if not world.calibration_valid:
            return False, "workspace not calibrated (all 4 corner markers must be visible)"
        if self.layout_problem:
            return False, self.layout_problem
        for o in self.exp["objects"]:
            bid = o["id"]
            if not world.fresh(bid):
                return False, f"box {bid} (marker {o['marker_id']}) not visible"
            if world.objects[bid]["zone"] != "source":
                return False, f"box {bid} must start fully inside Source"
        return True, "ready"

    # ---- main tick ----------------------------------------------------------
    def update(self, world, events, now):
        out = []
        if not self.started:
            ok, self.ready_reason = self._ready(world)
            self.status = READY if ok else SETUP
            return out

        # 1) consume OCTAR evidence for the active step
        for ev in events:
            if ev.get("type") != "action" or self.active_step is None:
                continue
            obj = self.steps[self.active_step]["object"]
            if ev["object_id"] != obj:
                continue
            if ev["action"] == "MOVE" and ev["status"] in ("START", "ONGOING"):
                self.observed_transfer = True
            if ev["action"] == "RELEASE" and ev["status"] == "COMPLETED" and self.observed_transfer:
                self.release_seen = True
        if self.active_step is not None:
            o = world.objects[self.steps[self.active_step]["object"]]
            if o["held_by"] and self.grasp_pos and o["position"] and world.fresh(o["id"]):
                dx = o["position"][0] - self.grasp_pos[0]
                dy = o["position"][1] - self.grasp_pos[1]
                if (dx * dx + dy * dy) ** 0.5 >= config.TRANSFER_MIN_MM:
                    self.observed_transfer = True

        # 2) derive current issues from physical state; placement errors are sticky until
        #    there is direct evidence of correction (the box is settled again)
        issues = self._derive_issues(world, now)
        for k, i in self.issues.items():
            if k not in issues and i["code"] in STICKY and i.get("object") and \
                    not world.settled(i["object"]):
                issues[k] = i
        new_keys = set(issues) - set(self.issues)
        cleared = set(self.issues) - set(issues)
        for k in sorted(new_keys):
            i = issues[k]
            out.append({"type": "error" if i["severity"] == "error" else "uncertainty",
                        "code": i["code"], "object_id": i.get("object"), "message": i["message"],
                        "correction": i["correction"], "timestamp_ms": int(now)})
        for k in sorted(cleared):
            i = self.issues[k]
            out.append({"type": "recovery", "code": i["code"], "object_id": i.get("object"),
                        "message": f"resolved: {i['message']}", "timestamp_ms": int(now)})
        self.issues = issues

        # 3) advance the FSM only when nothing blocks it
        blocked = bool(issues) or self.user_paused
        if not blocked:
            out += self._advance(world, now)

        all_done = len(self.completed_steps) == len(self.steps)
        if self.user_paused:
            self.status = PAUSED
        elif issues:
            self.status = BLOCKED
        elif all_done and self._final_state_ok(world):
            if self.status != COMPLETE:
                out.append({"type": "verification", "code": "PROCEDURE_COMPLETE",
                            "message": "all steps verified; final state confirmed",
                            "order": list(self.completion_order), "timestamp_ms": int(now)})
            self.status = COMPLETE
        else:
            self.status = RUNNING
        return out

    def _final_state_ok(self, world):
        return all(world.settled(s["object"]) and world.still_in(s["object"], s["destination"])
                   for s in self.steps.values())

    def _derive_issues(self, world, now):
        issues = {}

        def add(code, obj, msg, corr, severity="error"):
            issues[f"{code}:{obj}"] = {"code": code, "object": obj, "message": msg,
                                       "correction": corr, "severity": severity}

        if world.last_frame_ms is None or now - world.last_frame_ms > config.STREAM_STALE_MS:
            add("NO_FRAMES", None, "camera stream stalled", "check the phone camera page / Wi-Fi",
                "uncertainty")
            return issues
        if not world.calibration_valid:
            add("CALIBRATION_INVALID", None, "camera moved or corner markers hidden",
                "keep the camera fixed; make all four corner markers visible to recalibrate",
                "uncertainty")

        active_obj = self.steps[self.active_step]["object"] if self.active_step else None
        for o in self.exp["objects"]:
            bid = o["id"]
            w = world.objects.get(bid)
            sid = self.step_of.get(bid)
            if w is None or not world.fresh(bid):
                age = None if w is None else w["age_ms"]
                if age is None or age > config.LOSS_TOL_MS:
                    add("OCCLUDED", bid, f"box {bid} marker not visible — state PENDING",
                        f"clear the view of box {bid}'s top marker; advancement held until it is seen",
                        "uncertainty")
                continue
            zone, held, settled = w["zone"], w["held_by"] is not None, world.settled(bid)
            if w["label"] == "UNKNOWN" and not settled:
                add("UNCERTAIN_INTERACTION", bid, f"interaction with box {bid} could not be verified",
                    f"repeat the action on box {bid} with hand and marker clearly visible",
                    "uncertainty")
            if sid is None:
                continue
            step = self.steps[sid]
            dest = step["destination"]
            if sid in self.completed_steps:
                if held or not world.still_in(bid, dest):
                    add("COMPLETED_DISPLACED", bid,
                        f"verified box {bid} was moved out of {zone_label(dest)}",
                        f"restore box {bid} fully inside {zone_label(dest)}")
                continue
            if not self.is_available(sid):
                if held or (zone != "source" and (settled or zone is not None)):
                    deps = ", ".join(self._step_name(d) for d in step["depends_on"]
                                     if d not in self.completed_steps)
                    add("DEPENDENCY_VIOLATION", bid,
                        f"box {bid} moved before {deps} is complete",
                        f"return box {bid} to Source; complete {deps} first")
                continue
            # available step
            if active_obj is not None and bid != active_obj:
                if held or (zone != "source" and (settled or zone is not None)):
                    add("CONCURRENT_TRANSFER", bid,
                        f"box {bid} moved while {self._step_name(self.active_step)} is in progress",
                        f"one transfer at a time: return box {bid} to Source")
                continue
            if settled and zone not in ("source", dest):
                if zone is None:
                    add("PLACEMENT_INCOMPLETE", bid,
                        f"box {bid} is not fully inside {zone_label(dest)}"
                        + (f" (overlaps {', '.join(zone_label(z) for z in w['overlaps'])})" if w["overlaps"] else ""),
                        f"move box {bid} so its whole footprint is inside {zone_label(dest)}")
                else:
                    add("WRONG_DESTINATION", bid,
                        f"box {bid} placed in {zone_label(zone)}; expected {zone_label(dest)}",
                        f"move box {bid} to {zone_label(dest)}")
            elif settled and zone == dest and not (self.active_step == sid and self.observed_transfer):
                add("UNVERIFIED_TRANSFER", bid, f"transfer of box {bid} was not observed",
                    f"return box {bid} to Source and repeat the transfer visibly", "uncertainty")
        return issues

    def _advance(self, world, now):
        out = []

        def transition(sid, new, why):
            old = self.step_state[sid]
            if old != new:
                self.step_state[sid] = new
                out.append({"type": "verification", "code": "STEP_STATE", "step_id": sid,
                            "from": old, "to": new, "reason": why, "timestamp_ms": int(now)})

        # start an available step on established control
        if self.active_step is None:
            for sid in self.available_steps():
                bid = self.steps[sid]["object"]
                if world.objects[bid]["held_by"]:
                    self.active_step = sid
                    self.observed_transfer = False
                    self.release_seen = False
                    self.grasp_pos = world.objects[bid]["grasp_pos"] or world.objects[bid]["position"]
                    transition(sid, GRASPED, f"grasp on {bid} established")
                    break
        if self.active_step is None:
            return out

        sid = self.active_step
        step = self.steps[sid]
        bid, dest = step["object"], step["destination"]
        o = world.objects[bid]
        st = self.step_state[sid]
        held = o["held_by"] is not None

        if st == GRASPED:
            if self.observed_transfer:
                transition(sid, IN_TRANSIT, "observed transfer (MOVE under control)")
            elif not held:
                transition(sid, WAITING, "released without transfer")
                self.active_step = None
                return out
        st = self.step_state[sid]
        if st == IN_TRANSIT and not held and self.release_seen:
            transition(sid, PLACE_CHECK, "release evidence")
        st = self.step_state[sid]
        if st == PLACE_CHECK:
            if held:
                transition(sid, IN_TRANSIT, "box re-grasped")
                self.release_seen = False
            elif world.settled(bid) and o["zone"] == "source":
                transition(sid, WAITING, "box returned to Source")
                self.active_step = None
                self.observed_transfer = False
            elif self._completion_ok(sid, world):
                transition(sid, VERIFIED, "all completion conditions met")
                self.completed_steps.add(sid)
                self.completion_order.append(sid)
                self.active_step = None
                out.append({"type": "verification", "code": "STEP_VERIFIED", "step_id": sid,
                            "object_id": bid, "destination": dest, "timestamp_ms": int(now)})
        return out

    def _completion_ok(self, sid, world):
        s = self.steps[sid]
        bid = s["object"]
        o = world.objects[bid]
        return (set(s["depends_on"]).issubset(self.completed_steps)   # valid dependencies
                and self.active_step == sid                            # correct object
                and self.observed_transfer                             # observed transfer
                and o["zone"] == s["destination"]                      # full footprint in dest
                and o["stationary_ms"] >= config.STATIONARY_MS         # stationary confirmation
                and self.release_seen and o["held_by"] is None         # release evidence
                and world.fresh(bid))                                  # valid current observation

    def snapshot(self):
        return {
            "status": self.status,
            "started": self.started,
            "ready_reason": self.ready_reason,
            "completed_steps": sorted(self.completed_steps),
            "completion_order": list(self.completion_order),
            "available_steps": self.available_steps(),
            "active_step": self.active_step,
            "observed_transfer": self.observed_transfer,
            "steps": [{"id": sid, "object": s["object"], "destination": s["destination"],
                       "depends_on": s["depends_on"], "state": self.step_state[sid],
                       "available": self.is_available(sid)} for sid, s in self.steps.items()],
            "issues": list(self.issues.values()),
            "error": next((i for i in self.issues.values() if i["severity"] == "error"), None),
        }
