from collections import Counter
import unittest
from unittest.mock import Mock

from core.evaluation import measure, select_runs
from core.evaluation_report import summarise
from core.experiment import build_manifest, frames
from core.microphone import VoskMicrophone
from core.voice_activity import FRAME_BYTES, VoiceActivityUpdate


class EvaluationTests(unittest.TestCase):
    def test_manifest_reproducible_and_balanced(self):
        runs = build_manifest()
        self.assertEqual(runs, build_manifest())
        self.assertEqual(len({row["run_id"] for row in runs}), 144)
        self.assertEqual(Counter(row["kind"] for row in runs), {
            "approach": 60, "stop": 10, "reject": 20, "expression": 30, "dialogue": 24,
        })
        self.assertEqual([row["condition"] for row in runs[-4:]], ["cold"] * 4)
        self.assertEqual(len({row["prompt"] for row in runs}), 19)
        self.assertEqual(len(select_runs("pilot")), 11)
        with self.assertRaises(ValueError):
            select_runs("invalid")

    def test_audio_padding_does_not_drop_tail(self):
        data = list(frames(bytes(FRAME_BYTES) + b"ab"))
        self.assertEqual(len(data), 52)
        self.assertEqual(data[1][:2], b"ab")
        self.assertTrue(all(len(frame) == FRAME_BYTES for frame in data))

    def test_partial_stop_discards_motion_fragment_until_next_turn(self):
        transcripts = []
        decoder = VoskMicrophone(".", transcripts.append, self.fail)
        decoder.voice_gate = Mock()
        decoder.voice_gate.process.side_effect = [
            VoiceActivityUpdate((b"one", b"two"), started=True),
            VoiceActivityUpdate((b"three",), ended=True),
        ]
        decoder.recognizer = Mock()
        decoder.recognizer.AcceptWaveform.return_value = False
        decoder.recognizer.PartialResult.return_value = '{"partial":"stop"}'
        decoder.feed_frame(b"start")
        decoder.feed_frame(b"end")
        self.assertEqual(transcripts, ["stop"])
        self.assertEqual(decoder.recognizer.AcceptWaveform.call_count, 1)
        decoder.recognizer.FinalResult.assert_called_once()
        decoder.recognizer.Reset.assert_called_once()

    def test_endpoint_stop_discards_tail_but_accepts_next_complete_release(self):
        transcripts = []
        decoder = VoskMicrophone(".", transcripts.append, self.fail)
        decoder.voice_gate = Mock()
        decoder.voice_gate.process.side_effect = [
            VoiceActivityUpdate((b"one", b"tail"), started=True),
            VoiceActivityUpdate((b"silence",), ended=True),
            VoiceActivityUpdate((b"next",), started=True, ended=True),
        ]
        decoder.recognizer = Mock()
        decoder.recognizer.AcceptWaveform.side_effect = [True, False]
        decoder.recognizer.PartialResult.return_value = '{"partial":""}'
        decoder.recognizer.Result.side_effect = [
            '{"text":"emergency stop"}',
            '{"text":"clear emergency stop","result":[{"conf":1}]}',
        ]
        decoder.recognizer.FinalResult.return_value = '{"text":"move to the bench"}'
        for frame in (b"start", b"end", b"release"):
            decoder.feed_frame(frame)
        self.assertEqual(transcripts, ["emergency stop", "clear emergency stop"])
        decoder.recognizer.FinalResult.assert_called_once()
        self.assertEqual(decoder.recognizer.AcceptWaveform.call_count, 2)

    def test_absent_results_stay_in_denominator(self):
        runs = [r for r in build_manifest() if r["case_id"] == "dialogue-1"]
        row = {"observed": "spoken", "passed": True, "response_s": 1.5}
        first_warm = next(r for r in runs if r["condition"] == "warm")
        stats = summarise(runs, {first_warm["run_id"]: row})
        self.assertEqual(stats["dialogue_warm"]["success_rate"], 0.2)
        self.assertEqual(stats["dialogue_warm"]["outcomes"]["missing_result"], 4)
        self.assertEqual(stats["dialogue_cold"]["timings"]["response_s"]["count"], 0)

    def test_speaker_request_alone_does_not_confirm_playback(self):
        run = select_runs("expression-happy-1-1")[0]
        events = [
            dict(command="stimulus", outcome="ended", monotonic_s=1),
            dict(command="face_display", outcome="emotion_started", monotonic_s=1.1, emotion="happy"),
            dict(command="arm_pose", outcome="emotion_started", monotonic_s=1.2, emotion="happy"),
            dict(command="voice_output", outcome="started", monotonic_s=1.3),
        ]
        self.assertFalse(measure(run, events, "emotion_started")["passed"])
        events.append(dict(command="voice_output", outcome="playback_state",
                           monotonic_s=1.4, speaking=True))
        result = measure(run, events, "emotion_started")
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["channel_spread_s"], 0.2)
        self.assertAlmostEqual(result["playback_response_s"], 0.4)
        del events[2]
        result = measure(run, events, "emotion_started")
        self.assertFalse(result["passed"])
        self.assertIsNone(result["channel_spread_s"])
        self.assertEqual(result["missing_channels"], ["arm_pose"])
