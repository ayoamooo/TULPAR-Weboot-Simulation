import math
import unittest

from core.command_policy import allow_action, parse_spoken_command
from core.head_motion import HeadMotion


class HeadMotionTests(unittest.TestCase):
    def test_greeting_lift_remains_visible_during_a_strong_speech_accent(self):
        for period in (.016, .032, .064):
            for accent in (0., .5, 1.):
                head = HeadMotion(natural_cues=True)
                previous = head.sample(0., "neutral")
                for i in range(1, round(1.28 / period) + 1):
                    pose = head.sample(i * period, "happy", waving=True, speaking=True, emphasis=accent)
                    for angle, before, speed in zip(pose, previous, head.SPEEDS):
                        self.assertLessEqual(abs(angle - before), speed * period + 1e-9)
                    if i == round(.128 / period):
                        self.assertLess(pose[1], -.05)
                    previous = pose
                self.assertAlmostEqual(pose[1], -.125 + accent * .012, places=3)
                self.assertEqual(head.sample(1.35, "happy", waving=True, locked=True), pose)
                self.assertEqual(head.velocities, (0., 0.))

    def test_greeting_does_not_override_look_or_change_the_lab_neck_response(self):
        head = HeadMotion(natural_cues=True)
        head.look("down", 0.)
        for tick in range(45):
            _, pitch = head.sample(tick * .032, "happy", speaking=True, waving=True)
        self.assertAlmostEqual(pitch, head.AIM["down"][1], places=3)
        lab = HeadMotion()
        lab.sample(0., "neutral")
        yaw, pitch = lab.sample(.032, "happy", speaking=True, waving=True)
        self.assertAlmostEqual(yaw, .02 * 81 * .032**2)
        self.assertAlmostEqual(pitch, -.105 * 81 * .032**2)

    def test_eyes_lead_the_neck_and_settle_without_a_jump(self):
        for direction, axis, sign in (("left", 0, 1), ("right", 0, -1),
                                      ("down", 1, 1), ("up", 1, -1)):
            head = HeadMotion()
            head.look(direction, 0)
            self.assertGreater(head.eye_lead(0)[axis] * sign, .85)
            for tick in range(55):
                head.sample(tick * .032, "neutral")
            self.assertLess(abs(head.eye_lead(1.76)[axis]), .005)
            self.assertEqual(head.eye_lead(4.), (0., 0.))
            head.sample(4.032, "neutral", locked=True)
            self.assertEqual(head.eye_lead(4.032), (0., 0.))

    def test_explicit_actions_and_safety_gate(self):
        for phrase, expected in (
            ("wave with your left hand", "wave_left"), ("wave your right arm", "wave_right"),
            ("wave right", "wave_right"), ("wave left", "wave_left"),
            ("Tulpar, look right please", "look_right"),
            ("turn your head to the left", "look_left"),
            ("look up", "look_up"), ("look down", "look_down"),
            ("face forward", "look_forward"), ("nod your head", "nod"),
            ("shake your head", "shake"), ("wave", "greet"),
        ):
            decision = parse_spoken_command(phrase)
            self.assertEqual(decision.action, expected)
            self.assertTrue(allow_action(decision, "tabletop", False))
            self.assertFalse(allow_action(decision, "floor", True))
        for phrase in ("do not look down", "I might nod", "don't wave", "look left and drive"):
            self.assertEqual(parse_spoken_command(phrase).action, "conversation")
        self.assertEqual(parse_spoken_command("look sad").emotion, "sad")

    def test_look_expires_and_navigation_overrides(self):
        head = HeadMotion()
        head.look("left", 0)
        for i in range(95):
            yaw, _ = head.sample(i * .032, "neutral")
        self.assertAlmostEqual(yaw, .48, places=3)
        for i in range(95, 150):
            yaw, _ = head.sample(i * .032, "neutral")
        self.assertLess(abs(yaw), .1)
        head.look("right", 4.8)
        for i in range(150, 200):
            yaw, pitch = head.sample(i * .032, "thinking", navigating=True, bearing=.32)
        self.assertAlmostEqual(yaw, .32, places=3)
        self.assertIsNone(head.aim)
        for i in range(200, 250):
            yaw, pitch = head.sample(i * .032, "thinking", navigating=True)
        self.assertLess(math.hypot(yaw, pitch), .001)

    def test_nod_and_shake_have_distinct_axes(self):
        for signal, axis in (("nod", 1), ("shake", 0)):
            head = HeadMotion()
            head.signal(signal, 0.)
            samples = [head.sample(i * .032, "neutral") for i in range(51)]
            self.assertGreater(max(p[axis] for p in samples), .11)
            self.assertLess(min(p[axis] for p in samples), -.035)
            self.assertTrue(all(p[1-axis] == 0 for p in samples))

    def test_speed_limits_and_stop(self):
        head = HeadMotion()
        previous = head.angles
        for i in range(300):
            if i % 40 == 0:
                head.look("left" if i % 80 else "right", i * .032)
            now = i * .032
            pose = head.sample(now, "surprised", speaking=True, navigating=i % 40 > 25,
                               bearing=math.pi)
            for axis, value in enumerate(pose):
                self.assertLessEqual(abs(value), head.LIMITS[axis])
                self.assertLessEqual(abs(value - previous[axis]), .032 * head.SPEEDS[axis] + 1e-8)
            previous = pose
        head.signal("nod", now)
        self.assertEqual(head.sample(now + .032, "happy", locked=True), previous)
        self.assertIsNone(head.gesture)
        self.assertEqual(head.velocities, (0., 0.))
        self.assertEqual(head.sample(math.nan, "neutral"), previous)
