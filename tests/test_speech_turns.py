"""Exercise speech turn boundaries without audio hardware."""
import json
from pathlib import Path
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from core.classroom_plan import room_count_query
from core.free_speech import SecondPass, SpeechTurn, UnclearSpeech, reconcile, spatial_vocabulary
from core.microphone import VoskMicrophone, elevated_noise_floor
from core.voice_activity import FRAME_BYTES, VoiceActivityUpdate


class SpeechTests(unittest.TestCase):
    def test_disputed_request_ending_requires_strong_first_pass_and_unresolved_meaning(self):
        a = "Would you mind acknowledging me with a small knot?"
        b = "would you mind acknowledging me with a small knife"
        self.assertEqual(reconcile(a, b, strong=True), UnclearSpeech(uncertain_ending=True))
        self.assertEqual(reconcile(a, b), SpeechTurn(a, b))
        self.assertIsInstance(reconcile("What is the capital of France?", "what is the capital of plants",
                                       strong=True), SpeechTurn)
        self.assertEqual(reconcile("Stop", b, strong=True), "stop")
        self.assertIsNone(reconcile("Go to the door", "never go to the door", strong=True))

    def test_only_complete_address_flags_a_failed_decode(self):
        self.assertFalse(UnclearSpeech.from_decodes("a robot is here", "Tulpar").addressed)
        self.assertTrue(UnclearSpeech.from_decodes("", "Hey robot, change it").addressed)
        self.assertTrue(UnclearSpeech.from_decodes("Tulpar, wait for me", "").addressed)

    def test_only_noisy_unresolved_strong_request_needs_a_second_opinion(self):
        def frame(level):
            return level.to_bytes(2, "little") * (FRAME_BYTES // 2)
        clean = (frame(3) + frame(1200)) * 24
        noisy = (frame(350) + frame(1200)) * 24 + bytes(FRAME_BYTES * 30)
        self.assertFalse(elevated_noise_floor(clean))
        self.assertTrue(elevated_noise_floor(noisy))
        self.assertFalse(elevated_noise_floor(bytes(FRAME_BYTES * 25)))
        mic = VoskMicrophone(".", Mock(), self.fail)
        mic.second_pass = Mock(ready=True, generation=3)
        mic.turn_generation = 3
        mic.turn_overflow = mic.safety_triggered = False
        request = "would you mind acknowledging me with a small knife"
        for audio, text in ((clean, request), (noisy, "can you wave please"),
                            (noisy, "why is the sky blue"), (noisy, request)):
            mic.turn_audio = audio
            mic.fragments = [{"text": text, "result": [{"conf": .99}] * len(text.split())}]
            mic._finish_turn()
        mic.second_pass.submit.assert_called_once_with(3, noisy, request, timestamps=None, strong=True)

    def test_spatial_hint_requires_both_a_relation_and_a_room_object(self):
        for phrase in ("", "Yes", "the nearest star", "turn to the board", "closest to the doorway"):
            self.assertIsNone(spatial_vocabulary(phrase))
        nouns = spatial_vocabulary("the seat furthest from the window").split(", ")
        self.assertIn("seat", nouns)
        self.assertFalse(set(nouns).intersection({"yes", "go", "resume", "stop"}))
        self.assertIsNone(reconcile("go to the nearest chair", "do not go to the nearest chair"))

    def test_whisper_carries_the_last_voiced_frame_and_the_endpoint(self):
        received = []
        worker = SecondPass(Path("."), Path("."), received.append, self.fail)
        worker.pending.put((0, b"test", "", (19.0, 19.58), False))
        with patch("core.free_speech.load_model", return_value=object()), patch(
            "core.free_speech.transcribe", return_value="Could you wave"
        ):
            def capture(value):
                received.append(value)
                worker.pending.put(None)
            worker.deliver = capture
            worker.run()
        self.assertEqual(received[0].last_voiced_at, 19.0)
        self.assertEqual(received[0].endpoint_at, 19.58)
        self.assertEqual(received[0].decoder, "whisper")

    def test_weak_second_decode_requests_a_repeat_instead_of_guessing(self):
        received = []
        worker = SecondPass(Path("."), Path("."), received.append, self.fail)
        worker.pending.put((0, b"test", "head over there", (1.0, 1.58), False))
        with patch("core.free_speech.load_model", return_value=object()), patch(
            "core.free_speech.transcribe", return_value=""
        ):
            def capture(value):
                received.append(value)
                worker.pending.put(None)
            worker.deliver = capture
            worker.run()
        self.assertIsInstance(received[0].transcript, UnclearSpeech)

    def test_delayed_transcript_cannot_unlock_or_remove_negation(self):
        for transcript in ("Yes", "go ahead", "Tulpar go ahead", "Yeah, go ahead", "resume the previous task",
                           "Clear emergency stop!", "switch to floor mode"):
            self.assertIsNone(reconcile(transcript, ""))
        self.assertIsNone(reconcile("Drive to the door", "do not drive to the door"))
        self.assertEqual(reconcile("Stop!", ""), "stop")
        self.assertEqual(reconcile("Wave", ""), SpeechTurn("Wave"))
        self.assertIsNone(reconcile("Move", ""))
        self.assertIsInstance(reconcile("Could you greet me", "could you great me"), SpeechTurn)

    def test_a_short_correction_preempts_a_stalled_long_decode(self):
        started, release, heard = Event(), Event(), Event()
        turns = []
        def decode(model, pcm, alternative):
            if model == "large":
                started.set()
                release.wait(5)
                return "Go to the board"
            return "Could you explain that"
        def receive(result):
            turns.append(result.text)
            heard.set()
        worker = SecondPass(Path("."), Path("large"), receive, self.fail, short_path=Path("small"))
        with patch("core.free_speech.load_model", side_effect=["large", "small"]), patch(
                "core.free_speech.transcribe", side_effect=decode):
            worker.pending.put((0, bytes(210000), "", None, False))
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                self.assertTrue(started.wait(3))
                worker.invalidate()
                self.assertTrue(worker.submit(worker.generation, b"second", ""))
                self.assertTrue(heard.wait(2))
            finally:
                release.set()
                worker.invalidate(close=True)
                thread.join(3)
            self.assertEqual(turns, ["Could you explain that"])
            self.assertFalse(thread.is_alive())

    def test_pending_queue_keeps_the_latest_complete_hypothesis(self):
        worker = SecondPass(Path("."), Path("."), self.fail, self.fail)
        worker.ready = True
        self.assertTrue(worker.submit(0, b"older", ""))
        self.assertTrue(worker.submit(0, b"newer", ""))
        self.assertEqual(worker.pending.get_nowait()[1], b"newer")
        self.assertEqual(worker.replaced, 1)
        worker.invalidate(close=True)
        self.assertFalse(worker.submit(0, b"stale", ""))

    def test_cancelled_worker_drops_old_decode(self):
        started, release, delivered = Event(), Event(), Event()
        output = []

        def decode(model, pcm, first_pass):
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
            worker.pending.put((0, b"first", "", None, False))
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

    def test_mixed_partial_sends_one_playback_cue_without_dispatch(self):
        out, cues = [], []
        mic = VoskMicrophone(".", out.append, self.fail, on_address=cues.append)
        mic.voice_gate = Mock()
        mic.voice_gate.process.return_value = VoiceActivityUpdate(
            (b"a", b"b"), started=True, voiced=True)
        mic.recognizer = Mock()
        mic.recognizer.AcceptWaveform.return_value = False
        mic.recognizer.PartialResult.return_value = '{"partial":"a robot how many"}'
        mic.feed_frame(b"test", captured_at=2)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].captured_at, 2)
        self.assertEqual(out, [])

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

    def test_read_only_count_can_ignore_a_misheard_connector(self):
        mic = VoskMicrophone(".", self.fail, self.fail, read_only_query=room_count_query)
        text = "how many chairs or in this room"
        result = {"text": text, "result": [{"conf": 1.0}] * len(text.split())}
        self.assertIsNone(mic._read_only_transcript(result))
        result["result"][3] = {"conf": .53}
        self.assertEqual(mic._read_only_transcript(result), "how many chairs in this room")
        result["text"] += " and drive away"
        self.assertIsNone(mic._read_only_transcript(result))

    def test_read_only_shortcut_rejects_any_trailing_action(self):
        out = []
        mic = VoskMicrophone(".", out.append, self.fail, read_only_query=room_count_query)
        mic.second_pass = Mock(ready=True, generation=3)
        mic.turn_generation = 3
        mic.turn_overflow = mic.safety_triggered = False
        base = "hey robot could you tell me how many chairs are in this room"
        for request in (base, base + " and drive to the door"):
            mic.turn_audio = b"speech"
            mic.fragments = [{"text": request, "result": [{"conf": .82}] * len(request.split())}]
            mic._finish_turn()
        self.assertEqual(out, [SpeechTurn(base)])
        mic.second_pass.submit.assert_called_once_with(3, b"speech", base + " and drive to the door")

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
