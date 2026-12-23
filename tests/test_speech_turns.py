"""Exercise speech turn boundaries without audio hardware."""
import json
from pathlib import Path
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from core.free_speech import SecondPass, SpeechTurn, reconcile
from core.microphone import VoskMicrophone
from core.voice_activity import VoiceActivityUpdate


class SpeechTests(unittest.TestCase):
    def test_delayed_transcript_cannot_unlock_or_remove_negation(self):
        for transcript in ("Yes", "go ahead", "Tulpar go ahead", "Yeah, go ahead", "resume the previous task",
                           "Clear emergency stop!", "switch to floor mode"):
            self.assertIsNone(reconcile(transcript, ""))
        self.assertIsNone(reconcile("Drive to the door", "do not drive to the door"))
        self.assertEqual(reconcile("Stop!", ""), "stop")
        self.assertIsInstance(reconcile("Could you greet me", "could you great me"), SpeechTurn)

    def test_cancelled_worker_drops_old_decode(self):
        started, release, delivered = Event(), Event(), Event()
        output = []

        def decode(model, pcm):
            started.set()
            release.wait(3)
            return "Could you wave" if pcm == b"first" else "Could you nod"

        def receive(turn):
            output.append(turn.text)
            delivered.set()

        worker = SecondPass(Path("."), Path("."), receive, self.fail)
        with patch("core.free_speech.load_model", return_value=object()), patch(
            "core.free_speech.transcribe", side_effect=decode
        ):
            worker.pending.put((0, b"first", ""))
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                self.assertTrue(started.wait(3))
                worker.invalidate()
                worker.submit(worker.generation, b"second", "")
                release.set()
                self.assertTrue(delivered.wait(3))
                self.assertEqual(output, ["Could you nod"])
            finally:
                worker.invalidate(close=True)
                thread.join(3)
            self.assertFalse(thread.is_alive())

    def listener(self, results):
        output = []
        mic = VoskMicrophone(".", output.append, self.fail)
        mic.second_pass = Mock(ready=True, generation=1)
        mic.voice_gate = Mock()
        mic.voice_gate.process.side_effect = [
            VoiceActivityUpdate((b"one",), started=True),
            VoiceActivityUpdate((b"two",), ended=True),
        ]
        mic.recognizer = Mock()
        mic.recognizer.AcceptWaveform.side_effect = (True, False)
        mic.recognizer.PartialResult.return_value = '{"partial":""}'
        mic.recognizer.Result.side_effect = [
            json.dumps({"text": t, "result": [{"conf": 1}]}) for t in results
        ]
        mic.feed_frame(b"a")
        mic.feed_frame(b"b")
        return mic, output

    def test_strong_single_segment_skips_second_decode_but_keeps_semantic_gate(self):
        out = []
        mic = VoskMicrophone(".", out.append, self.fail)
        mic.second_pass = Mock(ready=True, generation=3)
        mic.turn_generation = 3
        mic.turn_overflow = mic.safety_triggered = False
        for confidence in (1.0, .7):
            mic.turn_audio = b"speech"
            mic.fragments = [{"text": "can you wave please",
                              "result": [{"conf": 1.0}] * 3 + [{"conf": confidence}]}]
            mic._finish_turn()
        self.assertEqual(out, [SpeechTurn("can you wave please")])
        mic.second_pass.submit.assert_called_once_with(3, b"speech", "can you wave please")

    def test_fragments_do_not_launch_an_early_action(self):
        mic, output = self.listener(["go to the door", "and then nod"])
        self.assertEqual(output, [])
        mic.second_pass.submit.assert_called_once_with(1, b"onetwo", "go to the door and then nod")
        self.assertIsNone(mic.turn_audio)
        self.assertFalse(mic.fragments)

    def test_immediate_stop_and_short_ack_do_not_wait_for_whisper(self):
        for words, expected in ((["stop"], "stop"), (["yes", ""], "yes")):
            mic, output = self.listener(words)
            self.assertEqual(output, [expected])
            mic.second_pass.submit.assert_not_called()
