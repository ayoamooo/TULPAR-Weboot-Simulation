import unittest

from core.voice_activity import VoiceActivityGate


class _FakeVad:
    def is_speech(self, frame, sample_rate):
        if sample_rate != 16_000:
            raise AssertionError("Unexpected sample rate")
        return frame == b"S"


class VoiceActivityGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = VoiceActivityGate(
            _FakeVad(),
            frame_bytes=1,
            pre_roll_frames=5,
            activation_speech_frames=3,
            release_silence_frames=4,
        )

    def test_idle_silence_is_not_forwarded_to_recognizer(self):
        for _ in range(20):
            update = self.gate.process(b"_")
            self.assertEqual(update.frames, ())
            self.assertFalse(update.started)
            self.assertFalse(update.ended)
        self.assertFalse(self.gate.active)

    def test_activation_forwards_preroll_and_current_speech_frame(self):
        self.gate.process(b"_")
        self.gate.process(b"S")
        self.gate.process(b"_")
        self.gate.process(b"S")
        update = self.gate.process(b"S")
        self.assertTrue(update.started)
        self.assertEqual(update.frames, (b"_", b"S", b"_", b"S", b"S"))
        self.assertTrue(self.gate.active)

    def test_gate_forwards_active_audio_then_closes_after_release_silence(self):
        for frame in (b"S", b"S", b"S"):
            self.gate.process(frame)
        self.assertEqual(self.gate.process(b"S").frames, (b"S",))
        for _ in range(3):
            update = self.gate.process(b"_")
            self.assertEqual(update.frames, (b"_",))
            self.assertFalse(update.ended)
        final = self.gate.process(b"_")
        self.assertEqual(final.frames, (b"_",))
        self.assertTrue(final.ended)
        self.assertFalse(self.gate.active)
        self.assertEqual(self.gate.process(b"_").frames, ())

    def test_gate_can_start_a_new_utterance_after_release(self):
        for frame in (b"S", b"S", b"S"):
            self.gate.process(frame)
        for _ in range(4):
            self.gate.process(b"_")
        for frame in (b"S", b"S"):
            self.assertFalse(self.gate.process(frame).started)
        update = self.gate.process(b"S")
        self.assertTrue(update.started)
        self.assertEqual(update.frames, (b"S", b"S", b"S"))

    def test_frame_size_must_match_vad_input(self):
        with self.assertRaisesRegex(ValueError, "Expected a 1-byte audio frame"):
            self.gate.process(b"too long")

    def test_pre_roll_must_be_long_enough_for_activation(self):
        with self.assertRaisesRegex(ValueError, "Pre-roll must contain"):
            VoiceActivityGate(_FakeVad(), frame_bytes=1, pre_roll_frames=2, activation_speech_frames=3)

    def test_default_gate_rejects_short_transients_and_opens_on_sustained_speech(self):
        gate = VoiceActivityGate(_FakeVad(), frame_bytes=1)
        for frame in [b"_"] * 5 + [b"S"] * 11:
            self.assertFalse(gate.process(frame).started)
        self.assertTrue(gate.process(b"S").started)

    def test_default_gate_does_not_open_for_isolated_speech_like_transients(self):
        gate = VoiceActivityGate(_FakeVad(), frame_bytes=1)
        for frame in [b"S", b"_", b"_", b"S", b"_", b"S"] + [b"_"] * 30:
            self.assertFalse(gate.process(frame).started)
        self.assertFalse(gate.active)


if __name__ == "__main__":
    unittest.main()
