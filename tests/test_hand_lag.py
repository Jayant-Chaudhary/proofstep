"""Hand tracking on the board is slow and late; normal-speed transfers must still count."""
import copy
import unittest

from sim import Sim, SOURCE_POS
from perception.tracking import HandTracker


class LaggedHands(HandTracker):
    """Board behaviour: one result every `lag` ms, describing a frame that is `lag` ms old."""

    def __init__(self, lag):
        super().__init__()
        self.lag, self.job = lag, None

    def update(self, dets, now):
        if self.job and now - self.job[0] >= self.lag:
            super().update(self.job[1], self.job[0])
            self.job = None
        if self.job is None:
            self.job = (now, copy.deepcopy(dets))


def lagged(lag):
    s = Sim()
    s.hands = LaggedHands(lag)
    return s


class TestHandLag(unittest.TestCase):
    def test_full_run_at_normal_speeds(self):
        for lag in (225, 350):
            for speed in (120, 200, 300, 450, 600):
                with self.subTest(lag=lag, speed=speed):
                    s = lagged(lag)
                    s.start()
                    for b, z in (("A", "zone_1"), ("B", "zone_2"), ("C", "zone_3")):
                        s.transfer(b, z, speed=speed)
                    self.assertEqual(s.val.status, "COMPLETE", s.val.issues)

    def test_box_moved_without_hand_is_not_verified(self):
        for hand in ((240, 400), (375, 160)):      # away, and waiting beside the destination
            with self.subTest(hand=hand):
                s = lagged(225)
                s.start()
                s.hand["palm"] = hand
                s.wait(500)
                for i in range(1, 11):
                    s.box_pos["A"] = (100 + 27.5 * i, 60)
                    s.tick()
                s.wait(2500)
                self.assertNotIn("STEP_VERIFIED", s.codes())
                self.assertIn("UNVERIFIED_TRANSFER", s.codes())

    def test_hand_passing_over_still_box_is_not_a_hold(self):
        s = lagged(225)
        s.start()
        s.hand["palm"] = (20, 60)
        s._glide((300, 60), 300)
        s.wait(1500)
        self.assertIsNone(s.octar.state["A"].held_by)
        self.assertEqual(s.box_pos["A"], SOURCE_POS["A"])

    def test_no_new_hold_when_hand_returns_after_release(self):
        s = lagged(225)
        s.start()
        s.transfer("A", "zone_1", speed=450)
        self.assertIn("STEP_VERIFIED", s.codes())
        s._glide(s.box_pos["A"], 500)
        s.wait(1500)
        self.assertIsNone(s.octar.state["A"].held_by)


if __name__ == "__main__":
    unittest.main()
