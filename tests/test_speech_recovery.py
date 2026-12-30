from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from core.microphone import VoskMicrophone
from core.speech_timing import TimedTranscript
from core.voice_activity import VoiceActivityGate, FRAME_BYTES
from core.voice_feedback import addressed_interruption, should_suppress_during_robot_speech
from tools.acoustic_check import matches
from tools.classroom_checks import SUITES, main


class SpeechRecoveryTests(unittest.TestCase):
    def test_fast_endpoint_is_limited_to_completed_questions(self):
        for hinted, expected in ((True, 14), (False, 29)):
            vad = MagicMock()
            gate = VoiceActivityGate(vad, activation_speech_frames=1,
                                     release_silence_frames=29, query_silence_frames=14)
            frame = bytes(FRAME_BYTES)
            vad.is_speech.return_value = True
            gate.process(frame)
            gate.read_only_end = hinted
            vad.is_speech.return_value = False
            for _ in range(expected - 1):
                self.assertFalse(gate.process(frame).ended)
            end = gate.process(frame)
            self.assertTrue(end.ended)
            self.assertEqual(end.early, hinted)

    def test_brief_addressed_followups_interrupt_without_authorising_actions(self):
        from core.free_speech import reconcile
        reply = "Light scatters as it passes through the atmosphere."
        for text in ("Tulpar why", "Hey robot repeat that", "Tulpar explain that again",
                     "Tulpar what is refraction", "Tulpar how so"):
            self.assertTrue(addressed_interruption(text, reply), text)
        for text in ("why", "Tulpar yes", "Tulpar resume", "Tulpar left",
                     "Tulpar go ahead", "Tulpar go there", "Tulpar clear emergency stop"):
            self.assertFalse(addressed_interruption(text, reply), text)
        self.assertFalse(addressed_interruption("Tulpar repeat that", "Please repeat that."))
        self.assertIsNotNone(reconcile("Tulpar why", "tulpar why"))
        self.assertIsNone(reconcile("Tulpar why", ""))

    def test_repeating_a_response_does_not_reissue_a_route(self):
        from core.classroom import Classroom
        c = MagicMock(last_utterance="Should I visit the board?")
        room = Classroom.__new__(Classroom)
        room.c, room.proposed = c, ("go_board",)
        room.handle("could you repeat that?")
        c.say.assert_called_once_with(c.last_utterance)
        c.command.assert_not_called()
        self.assertEqual(room.proposed, ("go_board",))

    def test_mentioning_a_robot_does_not_mute_the_speaker(self):
        from core.voice_activity import VoiceActivityUpdate
        import json
        for text in ("that robot is moving", "why is the robot here", "a robot passed by"):
            cues = []
            mic = VoskMicrophone(".", self.fail, self.fail, on_address=cues.append)
            mic.voice_gate = MagicMock()
            mic.voice_gate.process.return_value = VoiceActivityUpdate((b"x",), started=True, voiced=True)
            mic.recognizer = MagicMock()
            mic.recognizer.AcceptWaveform.return_value = False
            mic.recognizer.PartialResult.return_value = json.dumps({"partial":text})
            mic.feed_frame(b"x")
            self.assertFalse(cues)

    def test_a_map_answer_is_not_the_next_question(self):
        reply = "There are sixteen chairs in this room."
        self.assertFalse(should_suppress_during_robot_speech(
            "how many chairs are in this room", False, 3, last_utterance=reply))
        self.assertTrue(addressed_interruption("Tulpar, count the chairs", reply))
        self.assertFalse(addressed_interruption("Tulpar, count the chairs", "Should I count the chairs?"))
        self.assertFalse(addressed_interruption("Tulpar, go ahead", reply))

    def test_a_correction_can_share_the_words_of_the_proposal(self):
        change = "Go to the screen instead"
        self.assertTrue(addressed_interruption(change, "Should I go to the screen or the board?",
                                               task_active=True))
        self.assertFalse(addressed_interruption(change, "Should I go to the screen instead?",
                                                task_active=True))
        self.assertFalse(addressed_interruption(change, "I can see the screen."))

    def test_dropped_input_disarms_a_split_command_until_a_silent_boundary(self):
        out, errors = [], []
        listener = VoskMicrophone(Path("."), out.append, errors.append)
        listener._audio = Queue(maxsize=1)
        listener.recognizer = MagicMock()
        frame = bytes(FRAME_BYTES)
        listener._audio_callback(frame, 320, None, None)
        listener._audio_callback(frame, 320, None, None)
        self.assertEqual(len(errors), 1)
        _, _, epoch = listener._audio.get_nowait()
        self.assertNotEqual(epoch, listener._decode_epoch)
        gate = VoiceActivityGate(SimpleNamespace(is_speech=lambda *_: False))
        with patch("core.microphone.make_voice_gate", return_value=gate):
            listener._recover_capture(epoch)
        listener.recognizer.Reset.assert_called_once()
        listener.deliver("go to the board")
        listener.deliver("yes")
        listener.deliver("stop")
        self.assertEqual(out, ["stop"])
        for _ in range(gate.release_silence_frames):
            listener.feed_frame(frame)
        listener.deliver("wave")
        self.assertEqual(out, ["stop", "wave"])

    def test_acoustic_diagnostic_is_opt_in_and_cannot_forward_arbitrary_turns(self):
        self.assertNotIn("acoustic", SUITES)
        with self.assertRaises(ValueError):
            main("acoustic")
        def observed(text):
            return TimedTranscript(text, 1., 2., 3., "vosk")
        self.assertTrue(matches("interrupt", observed("hey robot how many chairs are in this room")))
        for phrase in ("go to the door", "yes", "how many chairs are in this room and move",
                       "what is gravity and tell me about the weather"):
            for case in ("count", "interrupt", "question", "stop"):
                self.assertFalse(matches(case, observed(phrase)))

    def test_clear_profile_accepts_a_full_chair_question_but_never_a_mixed_command(self):
        def heard(text):
            return TimedTranscript(text, 1., 2., 3., "vosk")

        request = heard("hey robot could you tell me how many chairs are in this room")
        self.assertFalse(matches("interrupt", request))
        self.assertTrue(matches("interrupt", request, profile="clear"))
        self.assertTrue(matches("stop", heard("please stop"), profile="clear"))
        self.assertFalse(matches("stop", heard("please stop")))
        for text in ("go to the door", "count the desks", "yes", "please stop and go",
                     "hey robot count the chairs then move", "what is gravity and walk"):
            for case in ("count", "question", "interrupt", "stop"):
                self.assertFalse(matches(case, heard(text), profile="clear"))
        self.assertFalse(matches("interrupt", heard("count the chairs"), profile="clear"))
        self.assertFalse(matches("stop", heard("stop"), profile="unknown"))

    def test_clear_profile_requires_explicit_microphone_opt_in(self):
        with self.assertRaises(ValueError):
            main("acoustic", acoustic_profile="clear")
        with self.assertRaises(ValueError):
            main("acoustic", speaker_mic=True, acoustic_profile="unknown")
        with self.assertRaises(ValueError):
            main("robot", acoustic_profile="clear")
