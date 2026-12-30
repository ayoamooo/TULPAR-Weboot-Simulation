"""Interactive movement stays bounded and cannot change the route or the D1 protocol."""
import math
import unittest
from unittest.mock import MagicMock

from core.classroom_drive import ClassroomDrive
from core.classroom_map import Place
from core.gestures import GestureMotion
from core.head_motion import HeadMotion
from core.voice_feedback import accent_at, accent_cues, speech_cues


class Embodiment(unittest.TestCase):
    def test_corner_preview_is_read_only_and_wraps_at_pi(self):
        robot = MagicMock()
        robot.getFromDef.return_value = None
        drive = ClassroomDrive(robot)
        drive.key = "door"
        drive.map_valid = True
        drive.places = {"door": Place((.1, 1.), (.1, 2.))}
        drive.route = [(0., 0.), (.1, 0.), (.1, 1.)]
        before = drive.route.copy()
        self.assertAlmostEqual(drive.look_bearing((0., 0.), 0.), math.atan2(.44, .1))
        self.assertEqual(drive.route, before)
        drive.route = [(-1., .001)]
        self.assertLess(abs(drive.look_bearing((0., 0.), -math.pi)), .01)
        self.assertIsNone(drive.look_bearing((math.nan, 0.), 1.))
        drive.clearance_deadline = 10.
        self.assertIsNone(drive.look_bearing((0., 0.), 0.))
        drive.cancel()
        self.assertIsNone(drive.look_bearing((0., 0.), 0.))

    def test_eyes_lead_a_corner_then_stop_on_lock_and_ignore_yaw_wrap(self):
        head = HeadMotion(natural_cues=True)
        for i in range(31):
            head.sample(i*.032, "neutral", navigating=True, bearing=3.1)
            if i == 0:
                self.assertGreater(head.eye_lead(0.)[0], .5)
                self.assertEqual(head.angles, (0., 0.))
        self.assertGreater(head.angles[0], .27)
        head.sample(1., "neutral", navigating=True, bearing=-3.1)
        self.assertGreater(head.eye_lead(1.)[0], -.02)
        old = head.angles
        self.assertEqual(head.sample(1.04, "neutral", locked=True), old)
        self.assertEqual(head.eye_lead(1.04), (0., 0.))
        self.assertIsNone(head.route_aim)

    def test_accents_are_sparse_mirrored_and_stop_at_a_pause(self):
        self.assertEqual(accent_cues(()), ())
        cues = accent_cues(speech_cues("Here are two objects. Which one is closer to the window?"))
        self.assertGreaterEqual(len(cues), 2)
        self.assertEqual(accent_at(cues, cues[-1][0] + .6), 0.)
        for i, (centre, weight) in enumerate(cues):
            if i:
                self.assertGreaterEqual(centre - cues[i-1][0], .86)
            self.assertAlmostEqual(accent_at(cues, centre), (-1)**i * weight)
            self.assertGreater(abs(accent_at(cues, centre - .15)), 0.)
            self.assertTrue(0. < weight <= 1.)

    def test_interruption_folds_arms_even_while_speaking(self):
        for sign in (1, -1):
            g = GestureMotion(natural_cues=True)
            for n in range(20):
                left, right = g.sample(n*.032, "neutral", speaking=True, accent=sign)
            self.assertGreater((left-right)*sign, .12)
            self.assertGreater(sum(g.wrists)*sign, .25)
            before = (g.angles, g.wrists)
            g.sample(.68, "happy", speaking=True, locked=True, waving=True)
            self.assertEqual((g.angles, g.wrists), before)
            for n in range(22, 77):
                g.sample(n*.032, "happy", speaking=True, navigating=True, waving=True, accent=1)
            self.assertEqual(g.angles, g.REST)
            self.assertEqual(g.wrists, (-.24, .24))
            self.assertIsNone(g.wave_time)

    def test_lab_gestures_ignore_classroom_cues(self):
        a, b = GestureMotion(), GestureMotion()
        for n in range(90):
            for g in (a, b):
                g.sample(n*.032, "happy", speaking=True, navigating=g is b,
                         accent=.5 if g is b else 0., emphasis=.7)
            self.assertEqual((a.angles, a.wrists), (b.angles, b.wrists))
