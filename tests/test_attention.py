import unittest
from core.head_motion import HeadMotion


class AttentionTests(unittest.TestCase):
    def test_listening_returns_to_rest_and_respects_locks(self):
        head = HeadMotion(natural_cues=True)
        for i in range(40):
            head.sample(i * .032, "neutral", listening=True)
        self.assertLess(head.angles[1], -.05)
        held = head.angles
        self.assertEqual(head.sample(1.3, "neutral", locked=True, thinking=True), held)
        for i in range(42, 85):
            head.sample(i * .032, "neutral")
        self.assertLess(abs(head.angles[1]), .005)

    def test_explicit_gaze_and_navigation_override_listening(self):
        for navigation in (False, True):
            a, b = (HeadMotion(natural_cues=True) for _ in range(2))
            for head in (a, b):
                head.look("right", 0.)
            for i in range(18):
                args = dict(navigating=navigation, bearing=.33)
                self.assertEqual(a.sample(i*.032, "neutral", listening=True, **args),
                                 b.sample(i*.032, "neutral", **args))
