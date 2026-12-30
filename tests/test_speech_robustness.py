"""Offline tests use synthetic byte arrays and fake decoders only."""
from array import array
import json
import unittest
from unittest.mock import MagicMock

from core.microphone import VoskMicrophone, rescue_stop
from core.speech_robustness import CASES, edits, intent, noisy


def heard(text, score=1.0):
    return {"text": text, "result": [{"word": word, "conf": score} for word in text.split()]}


class SpeechComparisonTests(unittest.TestCase):
    def test_reference_phrases_match_declared_intents(self):
        self.assertEqual(len(CASES), len(dict(CASES)))
        for phrase, expected in CASES:
            with self.subTest(phrase=phrase):
                self.assertEqual(intent(phrase), expected)

    def test_wer_and_reproducible_noise(self):
        self.assertEqual(edits("go to the desk", "go the door"), 2)
        self.assertEqual(edits("stop now", ""), 2)
        self.assertEqual(edits("wave", "wave"), 0)
        clip = array("h", [1500, -500, 32767, -32768] * 50).tobytes()
        self.assertEqual(noisy(clip, None, 4), clip)
        self.assertEqual(noisy(clip, 5, 4), noisy(clip, 5, 4))
        self.assertNotEqual(noisy(clip, 5, 4), noisy(clip, 5, 5))

    def test_secondary_can_only_stop_and_must_respect_negation(self):
        self.assertEqual(rescue_stop({}, heard("stop")), "stop")
        self.assertEqual(rescue_stop({}, heard("emergency stop")), "emergency stop")
        self.assertIsNone(rescue_stop({}, heard("stop", 0.79)))
        for text in ("stop [unk]", "go to the door", "release emergency stop", "wave", "nod"):
            self.assertIsNone(rescue_stop({}, heard(text)))
        for text in ("do not stop", "don't stop", "never stop", "if you stop", "start"):
            self.assertIsNone(rescue_stop(heard(text), heard("stop")))

    def test_secondary_stop_replaces_misheard_segment_once(self):
        output = []
        d = VoskMicrophone(".", output.append, self.fail, stop_assist=True)
        d.stop_decoder = MagicMock()
        d.recognizer = MagicMock()
        d.recognizer.Result.return_value = json.dumps(heard("stock"))
        d.stop_decoder.FinalResult.return_value = json.dumps(heard("stop"))
        d._finish_segment()
        self.assertEqual(output, ["stop"])
        self.assertTrue(d.safety_triggered)
        d.recognizer.Result.return_value = json.dumps(heard("emergency stop"))
        d._finish_segment()
        self.assertEqual(output, ["stop", "emergency stop"])
