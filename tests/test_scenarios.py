"""Acceptance scenarios from spec §09, run on synthetic trajectories.
Run: python -m unittest discover -s tests -v   (from the proofstep/ directory)"""
import copy
import json
import unittest

from sim import Sim, ZONE_CENTRE
import config
from executor.validator import validate_experiment


class TestStartup(unittest.TestCase):
    def setUp(self):
        self.exp = json.loads(config.EXPERIMENT_FILE.read_text())

    def test_valid_experiment(self):
        self.assertEqual(validate_experiment(self.exp), [])

    def test_cycle_and_bad_refs(self):
        e = copy.deepcopy(self.exp)
        e["steps"][0]["depends_on"] = [2]
        self.assertIn("dependency cycle", validate_experiment(e))
        e = copy.deepcopy(self.exp)
        e["steps"][1]["depends_on"] = [2]
        self.assertTrue(any("self-dependency" in x for x in validate_experiment(e)))
        e = copy.deepcopy(self.exp)
        e["objects"][1]["marker_id"] = 10
        self.assertIn("duplicate marker ids", validate_experiment(e))
        e = copy.deepcopy(self.exp)
        e["steps"][2]["destination"] = "zone_9"
        self.assertTrue(any("invalid destination" in x for x in validate_experiment(e)))

    def test_box_too_big_for_its_zone(self):
        e = copy.deepcopy(self.exp)
        e["objects"][1].update({"length_mm": 160, "width_mm": 90})   # B larger than zone_2 (150x80)
        errs = validate_experiment(e)
        self.assertTrue(any("zone_2 is smaller than box B" in x for x in errs), errs)

    def test_start_requires_boxes_in_source(self):
        s = Sim()
        s.box_pos["B"] = ZONE_CENTRE["zone_2"]
        s.wait(700)
        ok, msg = s.val.start(s.world)
        self.assertFalse(ok)
        self.assertIn("B", msg)


class TestOctar(unittest.TestCase):
    def test_action_sequence_and_event_ids(self):
        s = Sim()
        s.start()
        s.hand["palm"] = (420, 60)       # approach A from the open right side
        s.wait(500)
        s.transfer("A", "zone_1")
        acts = s.actions("A")
        labels = [a for a, st in acts if st == "START"]
        for needed in ("REACH", "GRASP", "MOVE", "RELEASE"):
            self.assertIn(needed, labels, acts)
        self.assertLess(labels.index("GRASP"), labels.index("MOVE"))
        self.assertLess(labels.index("MOVE"), labels.index("RELEASE"))
        moves = [e for e in s.events if e.get("type") == "action" and e["action"] == "MOVE" and e["object_id"] == "A"]
        self.assertEqual(len({e["event_id"] for e in moves}), 1, "one event id per continuing MOVE")
        self.assertIsNone(s.octar.state["A"].held_by)


class TestScenarios(unittest.TestCase):
    def test_A_B_C(self):
        s = Sim()
        s.start()
        for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3")):
            s.transfer(b, z)
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)
        self.assertEqual(s.val.completion_order, [1, 2, 3])
        self.assertNotIn("error", [e["type"] for e in s.events])

    def test_A_C_B(self):
        s = Sim()
        s.start()
        for b, z in (("A", "zone_1"), ("C", "zone_3"), ("B", "zone_2")):
            s.transfer(b, z)
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)
        self.assertEqual(s.val.completion_order, [1, 3, 2])

    def test_B_before_A_dependency_violation_then_correction(self):
        s = Sim()
        s.start()
        s.transfer("B", "zone_2")
        self.assertIn("DEPENDENCY_VIOLATION", s.codes("error"))
        self.assertEqual(s.val.status, "BLOCKED")
        self.assertEqual(s.val.completed_steps, set())
        s.transfer("B", to=(100, 150))                 # physical correction: back to source
        self.assertIn("DEPENDENCY_VIOLATION", s.codes("recovery"))
        self.assertEqual(s.val.status, "RUNNING")
        for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3")):
            s.transfer(b, z)
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)

    def test_C_before_A(self):
        s = Sim()
        s.start()
        s.transfer("C", "zone_3")
        self.assertIn("DEPENDENCY_VIOLATION", s.codes("error"))
        self.assertNotIn(3, s.val.completed_steps)

    def test_wrong_destination_then_fix(self):
        s = Sim()
        s.start()
        s.transfer("A", "zone_2")                      # wrong zone
        self.assertIn("WRONG_DESTINATION", s.codes("error"))
        self.assertNotIn(1, s.val.completed_steps)
        s.transfer("A", "zone_1")                      # correction
        self.assertIn("WRONG_DESTINATION", s.codes("recovery"))
        self.assertIn(1, s.val.completed_steps)

    def test_placement_incomplete(self):
        s = Sim()
        s.start()
        s.transfer("A", to=(300, 60))                  # straddles zone_1 edge
        self.assertIn("PLACEMENT_INCOMPLETE", s.codes("error"))
        self.assertNotIn(1, s.val.completed_steps)

    def test_completed_box_displaced_then_restored(self):
        s = Sim()
        s.start()
        s.transfer("A", "zone_1")
        s.transfer("B", "zone_2")
        s.transfer("A", to=(240, 60))                  # move verified A out of zone 1
        self.assertIn("COMPLETED_DISPLACED", s.codes("error"))
        s.transfer("C", "zone_3")                      # blocked: must not complete
        self.assertNotEqual(s.val.status, "COMPLETE")
        self.assertNotIn(3, s.val.completed_steps)
        s.transfer("A", "zone_1")                      # restore
        self.assertIn("COMPLETED_DISPLACED", s.codes("recovery"))
        s.transfer("C", to=(100, 240))                 # return C (moved while blocked) ...
        s.transfer("C", "zone_3")                      # ... and redo visibly
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)

    def test_occlusion_no_false_success(self):
        s = Sim()
        s.start()
        s.transfer("A", "zone_1", release=False)
        s.hidden.add("A")                              # marker occluded at placement
        s.release("A")
        self.assertIn("OCCLUDED", s.codes("uncertainty"))
        self.assertNotIn(1, s.val.completed_steps, "no success without visible evidence")
        self.assertEqual(s.val.status, "BLOCKED")
        s.hidden.clear()                               # visibility restored
        s.wait(1500)
        self.assertIn("OCCLUDED", s.codes("recovery"))
        self.assertIn(1, s.val.completed_steps)

    def test_concurrent_transfer(self):
        s = Sim()
        s.start()
        s.transfer("A", "zone_1")
        s.transfer("B", "zone_2", release=False)
        # second box pushed out of source by something else while B is active
        for _ in range(12):
            s.box_pos["C"] = (s.box_pos["C"][0] + 12, s.box_pos["C"][1])
            s.tick()
        s.wait(900)
        self.assertTrue({"CONCURRENT_TRANSFER", "UNCERTAIN_INTERACTION"} & set(s.codes()))

    def test_different_box_sizes(self):
        e = json.loads(config.EXPERIMENT_FILE.read_text())
        sizes = {"A": (100, 60, 40), "B": (120, 70, 50), "C": (80, 50, 30)}
        for o in e["objects"]:
            o["length_mm"], o["width_mm"], o["height_mm"] = sizes[o["id"]]
        self.assertEqual(validate_experiment(e), [])
        s = Sim(exp=e)
        self.assertEqual(s.boxes.tracks["B"].length, 120)
        s.start()
        s.transfer("A", "zone_1")
        s.transfer("B", to=(318, 150))          # big box B: footprint 258..378, overhangs zone_2
        self.assertIn("PLACEMENT_INCOMPLETE", s.codes("error"))
        s.transfer("B", "zone_2")
        s.transfer("C", "zone_3")
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)

    def test_verified_box_at_zone_edge_does_not_flicker(self):
        s = Sim()
        s.start()
        s.transfer("A", "zone_1")
        n = len(s.events)
        for i in range(60):                              # 100 mm box in 300..450: edge jitter
            s.box_pos["A"] = (344 + (i % 2) * 3, 60)
            s.tick()
        self.assertFalse([e for e in s.events[n:] if e.get("code") == "COMPLETED_DISPLACED"])
        s.box_pos["A"] = (310, 60)                       # really moved out
        s.wait(900)
        self.assertIn("COMPLETED_DISPLACED", [e.get("code") for e in s.events[n:]])

    def test_marker_only_fallback(self):
        s = Sim(marker_only=True)
        s.start()
        for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3")):
            s.transfer(b, z)
        self.assertEqual(s.val.status, "COMPLETE", s.val.issues)


if __name__ == "__main__":
    unittest.main()
