"""A reference to a place must never steer the base or outlive speech."""
import math
import unittest

from core.gestures import GestureMotion, Presentation
from core.head_motion import HeadMotion


class PresentationTests(unittest.TestCase):
    def test_absent_or_rear_targets_and_stale_times_have_no_gesture(self):
        for bearing, seconds in ((None, .5), (math.nan, 1.), (2., .6), (-2., .6), (.3, -1.),
                                 (.2, math.nan), (.6, 1.9)):
            self.assertIsNone(Presentation.at(bearing, seconds))

    def test_eyes_lead_the_arm_and_the_two_sides_mirror(self):
        poses = []
        for sign in (1, -1):
            head, arms = HeadMotion(natural_cues=True), GestureMotion(natural_cues=True)
            head.look("left", -10.)
            for i in range(32):
                t = i * .032
                cue = Presentation.at(sign * .87, t)
                yaw, _ = head.sample(t, "neutral", speaking=True, presentation=cue)
                left, right = arms.sample(t, "neutral", speaking=True, presentation=cue)
                if i == 0:
                    self.assertGreater(sign * head.eye_lead(t)[0], .7)
                    self.assertEqual((left, right), arms.REST)
            self.assertGreater(sign * yaw, .33)
            self.assertGreater(sign * (right - left), .44)
            poses.append((left, right))
        self.assertEqual(poses[0], poses[1][::-1])

    def test_cancel_lock_and_navigation_have_priority(self):
        cue = Presentation.at(.74, .8)
        for args in ({"speaking": False}, {"speaking": True, "locked": True},
                     {"speaking": True, "waving": True}, {"speaking": True, "navigating": True}):
            a, b = (GestureMotion(natural_cues=True) for _ in range(2))
            for i in range(20):
                self.assertEqual(a.sample(.032*i, "neutral", presentation=cue, **args),
                                 b.sample(.032*i, "neutral", **args))
                self.assertEqual(a.wrists, b.wrists)
