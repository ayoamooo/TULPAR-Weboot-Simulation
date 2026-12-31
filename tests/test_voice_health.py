from array import array
import json
from types import SimpleNamespace
from unittest import TestCase

from core.voice_health import InputMeter, voice_status
from tools.acoustic_check import diagnostic


def block(level=0):
    return array("h", [level, -3 if level else 0] * 160).tobytes()


class InputMeterTests(TestCase):
    def setUp(self):
        self.meter = InputMeter()
        self.mic = SimpleNamespace(meter=self.meter, recovering=False,
                                   voice_gate=SimpleNamespace(active=False), second_pass=None)
        self.controller = SimpleNamespace(voice_listener=self.mic, voice_input_active=True)

    def test_no_callbacks_is_distinct_from_a_silent_device(self):
        self.assertEqual(self.meter.read(.5), ("starting", None))
        for i in range(102):
            self.meter.observe(block(), i*.02)
        self.assertEqual(self.meter.read(2.04), ("silent", -90))
        self.assertEqual(self.meter.read(3.), ("stalled", None))
        self.meter.observe(block(16000), 3.1)
        self.assertEqual(self.meter.read(3.1, active=True), ("hearing", -6))

    def test_clip_indication_releases_and_capture_gaps_take_priority(self):
        self.meter.observe(block(-32768), 0.)
        self.assertEqual(self.meter.read(.1), ("peak", 0))
        self.meter.observe(block(0), 1.)
        self.assertEqual(self.meter.read(1.), ("ready", -26))
        self.meter.observe(block(32767), 1.1, gap=True)
        self.assertEqual(self.meter.read(1.1)[0], "gap")
        self.assertEqual(self.meter.read(1.1, recovering=True)[0], "gap")
        self.meter.observe(block(120), 3.)
        self.assertEqual(self.meter.read(3.)[0], "ready")

    def test_measurements_expose_only_numbers_and_known_labels(self):
        c = self.controller
        c.last_voice_timing = dict(voice_to_playback_s=1.25261, anchor="last_vad_voice",
                                   text="private words", decoder="private model name")
        self.meter.observe(block(-16384), 1., voiced=True)
        self.mic.second_pass = SimpleNamespace(ready=False, closed=False)
        expected = dict(state="ready", decoder="warming", peak_dbfs=-6, from_voice_s=1.253)
        self.assertEqual(voice_status(c, now=1.), expected)
        c.last_voice_timing["anchor"] = "recognition"
        self.mic.second_pass.ready = True
        status = voice_status(c, now=1.)
        self.assertEqual(status["decoder"], "whisper")
        self.assertNotIn("from_voice_s", status)
        self.assertEqual(status["from_decode_s"], 1.253)
        self.mic.second_pass.closed = True
        self.assertEqual(voice_status(c, now=1.)["decoder"], "vosk")
        self.assertNotIn("private", json.dumps(status))
        c.voice_input_active = False
        self.assertEqual(voice_status(c), {"state": "off"})

    def test_diagnostics_do_not_confuse_a_missed_question_with_missing_input(self):
        baseline = self.meter.latest
        def classify():
            return diagnostic(self.meter.latest.since(baseline), False, False, False)
        self.assertEqual(classify(), "no_input_frames")
        self.meter.observe(block(), 1.)
        self.assertEqual(classify(), "no_voice_detected")
        self.meter.observe(block(2000), 1.02, voiced=True)
        self.assertEqual(classify(), "phrase_not_matched")
        self.meter.observe(block(), 1.04, gap=True)
        self.assertEqual(classify(), "capture_gap")
        self.assertEqual(diagnostic({}, True, False, False), "playback_missing")
        self.assertEqual(diagnostic({}, True, True, False), "reply_or_interruption")
        self.assertEqual(diagnostic({}, True, True, True), "ok")
