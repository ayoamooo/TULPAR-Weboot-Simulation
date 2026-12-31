import unittest

from core.face_animation import display_oval_from_bounds, eye_pose, mouth_curve_points


class FaceAnimationTests(unittest.TestCase):
    def test_display_oval_bounds_convert_to_center_and_radii(self):
        self.assertEqual(display_oval_from_bounds(54, 81, 54, 62), (81, 112, 27, 31))

    def test_neutral_face_blinks_periodically(self):
        self.assertGreater(eye_pose("neutral", 1.0).left_open, 0.8)
        blink = eye_pose("neutral", 3.98)
        self.assertLess(blink.left_open, 0.1)
        self.assertEqual(blink.left_open, blink.right_open)

    def test_sleepy_and_thinking_have_distinct_expression_motion(self):
        sleepy = eye_pose("sleepy", 1.0)
        thinking = eye_pose("thinking", 1.0)
        self.assertLess(sleepy.left_open, thinking.left_open)
        self.assertGreater(thinking.pupil_x, 0.0)
        self.assertLess(thinking.pupil_y, 0.0)

    def test_wink_is_asymmetric(self):
        pose = eye_pose("wink", 2.5)
        self.assertNotEqual(pose.left_open, pose.right_open)

    def test_attention_shifts_have_fixations_and_blinks_with_variable_intervals(self):
        self.assertEqual(eye_pose("neutral", 1.1), eye_pose("neutral", 1.9))
        self.assertNotEqual(eye_pose("neutral", 1.1), eye_pose("neutral", 2.4))
        closed = [eye_pose("neutral", i / 50.).left_open <= .12 for i in range(1500)]
        onsets = [i for i in range(1, len(closed)) if closed[i] and not closed[i - 1]]
        self.assertGreater(len(onsets), 4)
        self.assertGreater(len({b - a for a, b in zip(onsets, onsets[1:])}), 3)

    def test_smile_and_frown_curves_use_supported_line_points(self):
        smile = mouth_curve_points("happy")
        frown = mouth_curve_points("sad")
        self.assertEqual(len(smile), 13)
        self.assertGreater(smile[6][1], smile[0][1])
        self.assertLess(frown[6][1], frown[0][1])
        self.assertEqual(mouth_curve_points("neutral"), ())


if __name__ == "__main__":
    unittest.main()
