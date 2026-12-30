import math
import unittest

from core.gestures import GestureMotion


class GestureTests(unittest.TestCase):
    def test_neutral_palms_follow_playback_once_regardless_of_prior_idle_time(self):
        from core.interaction import DEFAULT_JOINT_ONSET_RAD
        for idle in (32, 79, 182):
            motion = GestureMotion()
            for i in range(idle):
                motion.sample(i * .032, "neutral")
            rest = motion.wrists[1]
            offsets = []
            for i in range(42):
                motion.sample((idle + i) * .032, "neutral", speaking=True)
                offsets.append(motion.wrists[1] - rest)
            self.assertGreater(max(offsets[:6]), DEFAULT_JOINT_ONSET_RAD)
            self.assertLessEqual(max(offsets), .16 + 1e-8)
            self.assertAlmostEqual(max(offsets[28:]), 0, places=4)
            motion.sample((idle + 42) * .032, "neutral")
            self.assertIsNone(motion.speech_time)

    def test_locked_or_waving_pose_preempts_speech_beat(self):
        motion = GestureMotion()
        motion.sample(0, "neutral", speaking=True)
        motion.sample(.032, "neutral", speaking=True)
        pose = motion.angles, motion.wrists
        motion.sample(.064, "neutral", speaking=True, locked=True)
        self.assertEqual(pose, (motion.angles, motion.wrists))
        self.assertIsNone(motion.speech_time)
        motion.sample(.096, "neutral", speaking=True, waving=True)
        self.assertIsNone(motion.speech_time)

    def test_rest_and_speed_limits_for_all_modes(self):
        motion = GestureMotion()
        self.assertEqual(motion.sample(0, "neutral"), motion.REST)
        previous = motion.REST
        for step in range(1, 601):
            t = step * 0.032
            emotion = list(motion.POSES)[(step // 33) % len(motion.POSES)]
            angles = motion.sample(t, emotion, speaking=step % 3 != 0, waving=step % 80 < 25)
            for current, old in zip(angles, previous):
                self.assertLessEqual(abs(current), 0.75)
                self.assertLessEqual(abs(current - old), motion.MAX_SPEED * 0.032 + 1e-9)
            previous = angles

    def test_lock_holds_and_unlock_is_smooth(self):
        motion = GestureMotion()
        motion.sample(0, "neutral")
        pose = motion.sample(0.032, "happy")
        self.assertEqual(motion.sample(5, "sad", locked=True), pose)
        result = motion.sample(5.032, "surprised")
        self.assertLessEqual(abs(result[0] - pose[0]), 1.35 * 0.032 + 1e-9)

    def test_wave_uses_one_arm_and_returns_to_rest(self):
        motion = GestureMotion()
        for step in range(100):
            angles = motion.sample(step * 0.032, "neutral", waving=True)
        self.assertLess(angles[1], 0)
        self.assertEqual(angles[0], motion.REST[0])
        for step in range(100, 200):
            angles = motion.sample(step * 0.032, "neutral")
        self.assertEqual(angles, motion.REST)

    def test_invalid_time_does_not_move(self):
        motion = GestureMotion()
        self.assertEqual(motion.sample(math.nan, "happy"), motion.REST)

    def test_wrist_roll_is_rate_limited_and_holds_during_lock(self):
        motion = GestureMotion()
        samples = []
        for i in range(71):
            previous = motion.wrists
            motion.sample(i * .032, "happy", waving=True)
            for a, b in zip(previous, motion.wrists):
                self.assertLessEqual(abs(a - b), .032 * 2.95 + 1e-9)
                self.assertLess(abs(b), 1.45)
            samples.append(motion.wrists[1])
        self.assertGreater(max(samples[30:]) - min(samples[30:]), .6)
        held = motion.wrists
        motion.sample(3, "neutral", locked=True)
        self.assertEqual(motion.wrists, held)

    def test_wave_can_be_mirrored(self):
        left, right = GestureMotion(), GestureMotion()
        left.wave_side = "left"
        for i in range(70):
            self.assertEqual(left.sample(i * .032, "happy", waving=True),
                             right.sample(i * .032, "happy", waving=True)[::-1])
            self.assertEqual(left.wrists, tuple(-v for v in right.wrists[::-1]))
