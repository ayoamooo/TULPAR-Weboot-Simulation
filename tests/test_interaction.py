"""Stage 4: common interaction events, measured onsets and recovery cues."""

import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Thread
import types
import unittest
from unittest.mock import MagicMock, patch

from core.gestures import GestureMotion
from core.head_motion import HeadMotion
from core.interaction import InteractionRecorder
from core.speech_timing import TimedTranscript
from core.voice_feedback import addressed_interruption


ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_PATH = ROOT / "controllers" / "tulpar_controller" / "tulpar_controller.py"


def load_controller_module():
    webots_api = types.ModuleType("controller")
    webots_api.Supervisor = object
    webots_api.Keyboard = object
    name = "_tulpar_controller_interaction_test"
    spec = importlib.util.spec_from_file_location(name, CONTROLLER_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"controller": webots_api}):
        spec.loader.exec_module(module)
    return module


controller_module = load_controller_module()
TulparController = controller_module.TulparController


class RecorderTests(unittest.TestCase):
    def test_dispatch_and_measured_onsets_stay_separate(self):
        r = InteractionRecorder()
        rest = (0.0, 0.0, 0.54, 0.54, 0.0, 0.0)
        record = r.start("response", 2.0, 100.0, joints=rest, face_signature="neutral")
        self.assertEqual(record["id"], 1)
        r.dispatch("face", 2.0, 100.0, signature="neutral")
        r.dispatch("gaze", 2.0, 100.0, joints=rest)
        r.dispatch("arm", 2.0, 100.0, joints=rest)
        r.dispatch("speech", 2.0, 100.0)
        r.dispatch("movement", 2.0, 100.0)
        # Writing the same frame again is not an onset.
        self.assertIsNone(r.observe_face("neutral", 2.02, 100.02))
        face = r.observe_face("happy|2.10", 2.10, 100.10)
        self.assertEqual(face["channel"], "face")
        self.assertAlmostEqual(face["latency_s"], 0.10)
        self.assertAlmostEqual(face["wall_latency_s"], 0.10)
        # Sub-threshold sensor noise is not movement.
        quiet = (0.01, 0.0, 0.55, 0.54, 0.0, 0.0)
        self.assertEqual(r.observe_joints(quiet, 2.12, 100.12), [])
        moved = (0.06, 0.01, 0.60, 0.54, 0.05, 0.0)
        events = r.observe_joints(moved, 2.14, 100.14)
        self.assertEqual({event["channel"] for event in events}, {"gaze", "arm"})
        self.assertEqual(events[0]["signal"], "joint_sensor")
        self.assertIn("neck_yaw", {event.get("joint") for event in events})
        self.assertIsNone(r.observe_speaker(False, 2.16, 100.16))
        speech = r.observe_speaker(True, 2.20, 100.20)
        self.assertEqual(speech["signal"], "speaker_playback")
        self.assertIsNone(r.observe_motion(0.02, 2.22, 100.22))
        motion = r.observe_motion(0.40, 2.30, 100.30)
        self.assertEqual(motion["signal"], "wheel_sensor")
        summary = r.finish(2.5, 100.5)
        self.assertEqual(summary["kind"], "response")
        self.assertAlmostEqual(summary["response_time_s"], 0.10)
        self.assertAlmostEqual(summary["onset_spread_s"], 0.20)
        self.assertTrue(summary["within_response_2s"])
        self.assertTrue(summary["within_spread_0_25s"])
        for channel in ("face", "gaze", "arm", "speech", "movement"):
            self.assertTrue(summary["channels"][channel]["onset"])
        self.assertIsNone(r.active)

    def test_staggered_dispatch_missing_channel_and_wall_clock(self):
        r = InteractionRecorder()
        r.start("test", 1, 10)
        r.dispatch("face", 1.2, 10.3)
        r.observe_face("happy", 1.2, 10.3)
        r.dispatch("speech", 2.2, 11.6)
        r.observe_speaker(True, 2.2, 11.6)
        result = r.tick(2.3)
        self.assertEqual(result["response_time_s"], 0.2)
        self.assertEqual(result["onset_spread_s"], 1)
        self.assertEqual(result["channels"]["speech"]["offset_s"], 1.2)
        self.assertEqual(result["wall_onset_spread_s"], 1.3)
        self.assertFalse(result["within_spread_0_25s"])
        r.dispatch("face", 3, 12)
        r.observe_face("happy", 3.2, 12.1)
        r.dispatch("arm", 3.3, 12.3)
        result = r.tick(10)
        self.assertEqual(result["missing_channels"], ["arm"])
        self.assertIsNone(result["within_spread_0_25s"])
        self.assertIsNone(result["onset_spread_s"])

    def test_late_onset_after_expiry_and_history_bound(self):
        r = InteractionRecorder(expire_s=1.0, max_recent=2)
        r.start("response", 0.0, 10.0)
        r.dispatch("speech", 0.0, 10.0)
        self.assertIsNone(r.tick(0.5))
        expired = r.tick(1.0)
        self.assertEqual(expired["reason"], "expired")
        self.assertIsNone(r.observe_speaker(True, 1.2, 10.2))
        fresh = r.dispatch("speech", 1.1, 10.1)
        self.assertEqual(fresh["id"], 2)
        r.finish(1.5, 10.5)
        for i in range(4):
            r.start("response", 2.0 + i, 20.0 + i)
            r.finish(3.0 + i, 21.0 + i)
        self.assertEqual(len(r.recent), 2)
        self.assertEqual(r.recent[-1]["interaction_id"], 6)

    def test_dispatch_validation_and_snapshot_are_bounded(self):
        r = InteractionRecorder()
        with self.assertRaises(ValueError):
            r.dispatch("unknown", 1.0, 1.0)
        with self.assertRaises(ValueError):
            InteractionRecorder(joint_onset_rad=0)
        r.start("response", 1.0, 5.0)
        r.dispatch("speech", 1.0, 5.0)
        snap = r.snapshot()
        self.assertEqual(snap["active"]["dispatch"], ["speech"])
        self.assertEqual(snap["recent"], [])
        self.assertEqual(set(snap), {"active", "recent"})


def fake_controller():
    c = TulparController.__new__(TulparController)
    c.robot = types.SimpleNamespace(getTime=lambda: 10.0)
    c.events = []
    c.log = lambda *args, **kwargs: c.events.append((args, kwargs))
    c.interaction = InteractionRecorder()
    c.measured_joints = (0.0, 0.0, 0.54, 0.54, 0.0, 0.0)
    c.display_signature = "neutral|9.90|0.00|0.00|0"
    c.speaker = MagicMock()
    c.speaker.isSpeaking.return_value = False
    c.head_motion = HeadMotion()
    c.gestures = GestureMotion()
    c.action = None
    c.emergency_stop = False
    c.mode = "floor"
    c.latest_recognition = {}
    c.active_target_id = None
    c.last_recognition_time = None
    c.camera = MagicMock()
    c.camera.getWidth.return_value = 640
    c.camera.getHeight.return_value = 480
    c.face = MagicMock()
    c.last_face_frame_time = -1.0
    c.spoken_face_pending = False
    c.last_utterance = None
    c.last_robot_speech_time = None
    c.last_speaker_playback_state = False
    c.emotion = "neutral"
    c.aktobe = False
    return c


class ControllerInteractionTests(unittest.TestCase):
    def test_delayed_start_does_not_speak_over_a_typed_request(self):
        c = fake_controller()
        c.capture_phase = "starting"
        c.voice_listener = types.SimpleNamespace(connection="ready")
        c.voice_input_active, c.dialogue_pending_epoch = False, 3
        c.say = MagicMock()
        c.sync_capture()
        self.assertTrue(c.voice_input_active)
        c.say.assert_not_called()
        c.voice_listener.connection = "retry"
        c.sync_capture()
        self.assertFalse(c.voice_input_active)
        c.voice_listener.connection = "ready"
        c.dialogue_pending_epoch = None
        c.sync_capture()
        self.assertTrue(c.voice_input_active)
        c.say.assert_not_called()

    def test_only_a_safety_signal_can_cross_a_device_reset(self):
        c = fake_controller()
        c.capture_phase = "ready"
        c.voice_listener = types.SimpleNamespace(connection="ready", current_capture=lambda t: t >= 8)
        c.transcripts, c.voice_quality, c.voice_errors, c.dialogue_results = (Queue() for _ in range(4))
        c.dialogue_pending_epoch = None
        c.dispatch_spoken_text = MagicMock()
        c.speaker.isSpeaking.return_value = False
        for text, at in (("go to the door", 7.), ("stop", 7.7), ("nod", 9.)):
            c.transcripts.put(TimedTranscript(text, at, at+.2, at+.5, "vosk"))
        c.process_voice_io()
        self.assertEqual([v.args[0] for v in c.dispatch_spoken_text.call_args_list], ["stop", "nod"])

    def test_actual_playback_end_shortens_only_the_classroom_tail(self):
        from queue import Queue
        for classroom, expected in ((True, 1.3), (False, 6.3)):
            c = fake_controller()
            c.aktobe = classroom
            c.last_robot_speech_time = 9.
            c.last_speaker_playback_state = True
            c.robot_speech_guard_duration_s = 6.
            c.robot_speech_suppression_duration_s = 6.3
            c.voice_errors, c.voice_quality, c.transcripts, c.dialogue_results = (Queue() for _ in range(4))
            c.process_voice_io()
            self.assertAlmostEqual(c.robot_speech_suppression_duration_s, expected)

    @patch.dict(os.environ, TULPAR_LAUNCH_PRELOAD="")
    def test_only_classroom_preloads_before_device_setup(self):
        class ReachedKeyboard(Exception):
            pass
        with patch.object(controller_module, "Supervisor") as supervisor, \
                patch.object(controller_module, "Keyboard", side_effect=ReachedKeyboard), \
                patch.object(controller_module, "Thread") as thread:
            supervisor.return_value.getFromDef.return_value = None
            with self.assertRaises(ReachedKeyboard):
                TulparController()
            thread.assert_not_called()
            supervisor.return_value.getFromDef.return_value = object()
            with self.assertRaises(ReachedKeyboard):
                TulparController()
            thread.assert_called_once_with(target=controller_module.warm_local_dialogue,
                                           name="tulpar-dialogue-load", daemon=True)
            thread.return_value.start.assert_called_once_with()
            thread.reset_mock()
            os.environ["TULPAR_LAUNCH_PRELOAD"] = "1"
            with self.assertRaises(ReachedKeyboard):
                TulparController()
            thread.assert_not_called()

    def test_preload_is_never_in_the_dialogue_queue(self):
        c = fake_controller()
        c.aktobe = True
        c.evaluation_profile, c.auto_demo = "", False
        c.dialogue_requests = Queue()
        c.dialogue_requests.put(None)
        with patch.object(controller_module, "warm_local_dialogue") as preload:
            c._dialogue_loop()
        preload.assert_not_called()

    def test_waiting_for_a_new_seat_approach_does_not_require_old_waypoints(self):
        c = fake_controller()
        c.aktobe, c.action = True, "approach"
        drive = types.SimpleNamespace(key="chair_4L_1", places={}, clearance_deadline=13, map_valid=True)
        c.room = types.SimpleNamespace(drive=drive)
        self.assertIn("waiting for the path", c.describe_scene("status"))
        drive.clearance_deadline = None
        self.assertIn("can't verify", c.describe_scene("status"))

    @patch.object(controller_module, "draw_visor")
    def test_spoken_expression_is_rendered_on_first_output_frame_even_without_audio(self, draw):
        for audible in (True, False):
            with self.subTest(audible=audible):
                draw.reset_mock()
                c = fake_controller()
                c.chest_light, c.last_light = MagicMock(), None
                c.dialogue_pending_epoch = None
                c.transcripts, c.voice_errors, c.voice_quality, c.dialogue_results = (Queue() for _ in range(4))
                c.set_emotion("happy", spoken=True)
                c.say("That's a great question.")
                record = c.interaction.active
                self.assertIn("arm", record["dispatch"])
                self.assertIn("speech", record["dispatch"])
                self.assertNotIn("face", record["onset"])
                c.robot.getTime = lambda: 10.032
                c.speaker.isSpeaking.return_value = audible
                c.update_face_animation()
                draw.assert_not_called()
                c.process_voice_io()
                self.assertFalse(c.spoken_face_pending)
                self.assertEqual(draw.call_args.args[1], "happy")
                self.assertEqual(draw.call_args.kwargs["speaking"], audible)
                self.assertIn("face", record["onset"])
                self.assertEqual("speech" in record["onset"], audible)
                c.process_voice_io()
                draw.assert_called_once()

    @patch.object(controller_module, "draw_visor")
    def test_immediate_face_replaces_pending_reply(self, draw):
        c = fake_controller()
        c.set_emotion("happy", spoken=True)
        c.draw_face("angry")
        self.assertFalse(c.spoken_face_pending)
        self.assertEqual(c.emotion, "angry")
        draw.assert_called_once()

    def test_new_turn_overtakes_a_stalled_local_model_before_headers_or_mid_reply(self):
        for headers in (False, True):
            with self.subTest(headers=headers):
                self.check_stalled_model(headers)

    def check_stalled_model(self, headers):
        waiting, release = Event(), Event()
        calls = []

        class LocalModel(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                calls.append(self.rfile.read(int(self.headers["Content-Length"])))
                if len(calls) == 1:
                    if headers:
                        self.send_response(200)
                        self.send_header("Content-Length", "1000")
                        self.end_headers()
                        self.wfile.write(b'{"message":')
                        self.wfile.flush()
                    waiting.set()
                    release.wait(8)
                    return
                reply = json.dumps({"answer": "Light scatters in air."})
                body = json.dumps({"message": {"content": reply}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        c = fake_controller()
        c.aktobe = c.auto_demo = True  # skip the model preload
        c.evaluation_profile = None
        c.dialogue_epoch = 1
        c.dialogue_requests, c.dialogue_results = Queue(), Queue()
        worker = Thread(target=c._dialogue_loop, daemon=True)
        with ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as server, patch.dict(os.environ, {
            "TULPAR_OLLAMA_URL": "http://127.0.0.1:" + str(server.server_port),
            "TULPAR_LLM_BACKEND": "ollama",
        }):
            Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
            try:
                worker.start()
                c.dialogue_requests.put(controller_module.ClassroomRequest(1, "What is gravity?", (), ""))
                self.assertTrue(waiting.wait(3))
                c.cancel_pending_dialogue()
                c.dialogue_requests.put(controller_module.ClassroomRequest(2, "Why is the sky blue?", (), ""))
                first = c.dialogue_results.get(timeout=3)
                second = c.dialogue_results.get(timeout=3)
                self.assertEqual((first[1], first[3]), (1, None))
                self.assertEqual((second[1], second[3].response), (2, "Light scatters in air."))
                self.assertEqual(len(calls), 2)
            finally:
                release.set()
                c.dialogue_requests.put(None)
                worker.join(3)
                server.shutdown()
            self.assertFalse(worker.is_alive())

    def test_only_directed_uncertainty_can_pause_and_it_cannot_authorise_motion(self):
        c = fake_controller()
        c.aktobe = True
        c.room = MagicMock(current="go_door", queue=["wave"], proposed=(), waiting_image=False)
        c.dialogue_pending_epoch = None
        c.last_voice_retry = 9.9
        c.last_robot_speech_wall = 9
        c.robot_speech_suppression_duration_s = 4
        c.say = MagicMock()
        def report(directed):
            signal = controller_module.UnclearSpeech(addressed=directed)
            c.report_unclear_speech(TimedTranscript(signal, 9.9, 10, 10.1, "whisper"))
        with patch.object(controller_module.time, "monotonic", return_value=10.1):
            c.last_utterance = "I'm on my way."
            report(False)
            c.last_utterance = "I am Tulpar."
            report(True)
            c.last_utterance = "I'm on my way."
            c.emergency_stop = True
            report(True)
            c.room.cancel.assert_not_called()
            c.say.assert_not_called()
            c.emergency_stop = False
            report(True)
        c.room.cancel.assert_called_once_with(remember=True)
        self.assertEqual(c.say.call_args.args[1], "safety")
        c.room.handle.assert_not_called()

    def test_uncertain_ending_gets_a_specific_retry_without_a_pending_task(self):
        c = fake_controller()
        c.aktobe = True
        c.room = MagicMock(current=None, queue=[], proposed=(), waiting_image=False)
        c.room.drive.key = c.dialogue_pending_epoch = c.last_robot_speech_wall = None
        c.last_voice_retry = float("-inf")
        c.say = MagicMock()
        signal = controller_module.UnclearSpeech(uncertain_ending=True)
        timing = TimedTranscript(signal, 9, 9.5, 10, "whisper")
        c.report_unclear_speech(timing)
        c.report_unclear_speech(timing)
        c.say.assert_called_once()
        self.assertIn("last word", c.say.call_args.args[0])
        c.room.cancel.assert_not_called()

    def test_a_gesture_guess_is_never_a_pending_action_or_a_turn_in_chat(self):
        c = fake_controller()
        c.aktobe = True
        c.room = MagicMock(current=None, queue=[], proposed=(), waiting_image=False)
        c.room.drive.key = c.dialogue_pending_epoch = c.last_robot_speech_wall = None
        c.last_voice_retry = float("-inf")
        c.say = MagicMock()
        signal = controller_module.UnclearSpeech(uncertain_gesture=True)
        c.report_unclear_speech(TimedTranscript(signal, 9, 9.5, 10, "vosk"))
        self.assertIn("whole request", c.say.call_args.args[0])
        self.assertFalse(c.room.proposed)
        c.room.handle.assert_not_called()
        c.room.cancel.assert_not_called()

    def test_gesture_negation_disagreement_asks_without_authorising_a_plan(self):
        c = fake_controller()
        c.aktobe = True
        c.room = MagicMock(current=None, queue=[], proposed=(), waiting_image=False)
        c.room.drive.key = c.dialogue_pending_epoch = c.last_robot_speech_wall = None
        c.last_voice_retry = float("-inf")
        c.say = MagicMock()
        signal = controller_module.UnclearSpeech.from_decodes(
            "Visit the board and nod, then come back", "visit the board and not then come back")
        c.report_unclear_speech(TimedTranscript(signal, 9, 9.5, 10, "whisper"))
        self.assertIn("nod your head", c.say.call_args.args[0])
        c.room.handle.assert_not_called()
        self.assertNotIn("board", repr(signal))

    def test_a_new_map_question_invalidates_an_in_flight_answer(self):
        c = fake_controller()
        c.aktobe = True
        c.room = MagicMock(waiting_image=False)
        c.dialogue_pending_epoch = 4
        c.cancel_pending_dialogue = MagicMock()
        c.dispatch_spoken_text("How many chairs are in this room?", keyboard=True)
        c.cancel_pending_dialogue.assert_called_once_with()
        c.room.handle.assert_called_once()

    def test_voice_latency_breakdown_uses_wall_clock_and_never_emits_words(self):
        voice = TimedTranscript("Unlogged speech", 10, 10.58, 11.1, "vosk")
        measurements = voice.measurements(12.4, 12.44)
        self.assertEqual(measurements["voice_to_playback_s"], 2.44)
        self.assertEqual(measurements["endpoint_s"], .58)
        self.assertEqual(measurements["turn_to_dispatch_s"], 1.3)
        self.assertNotIn("Unlogged speech", str(measurements))
        stop = TimedTranscript("Stop", 20, None, 20.1, "vosk")
        self.assertEqual(stop.measurements(20.15, 20.2)["anchor"], "recognition")

    def test_partial_address_can_only_quiet_current_speech(self):
        c = fake_controller()
        c.aktobe = c.last_speaker_playback_state = True
        c.last_robot_speech_wall = 9.5
        c.robot_speech_suppression_duration_s = 12
        c.last_utterance = "I am a robot."
        c.action = "approach"
        with patch.object(controller_module.time, "monotonic", return_value=10):
            c.quiet_for_address(controller_module.AddressCue(9.9, "robot"))
            c.last_utterance = "The Earth rotates around its axis."
            c.quiet_for_address(controller_module.AddressCue(9.3, "robot"))
            c.speaker.stop.assert_not_called()
            c.quiet_for_address(controller_module.AddressCue(9.9, "robot"))
            c.quiet_for_address(controller_module.AddressCue(9.9, "robot"))
        c.speaker.stop.assert_called_once()
        self.assertEqual(c.action, "approach")
        self.assertEqual(c.robot_speech_suppression_duration_s, 12)

    def test_withdrawing_the_current_destination_can_interrupt_an_announcement(self):
        change = "Forget about the bookshelf, read the slide and explain it when you return"
        outgoing = "I am going to the red bookshelf."
        self.assertTrue(addressed_interruption(change, outgoing, active_destination="shelf"))
        for text, previous, active in (
            (change, outgoing, "door"), (change, outgoing, None), (change, change, "shelf"),
            ("Forget it and go to the door", outgoing, "shelf"),
            ('"Forget the bookshelf and read the slide"', outgoing, "shelf"),
            ("Go to the bookshelf and wave", outgoing, "shelf"),
        ):
            self.assertFalse(addressed_interruption(text, previous, active_destination=active))

    def test_explicit_change_interrupts_only_an_active_job_and_never_an_echo(self):
        outgoing = "Heading to the red bookshelf."
        self.assertTrue(addressed_interruption("Skip the board", "Should I visit the door then the board?",
                                               task_active=True))
        self.assertFalse(addressed_interruption("Skip the board", "Should I skip the board?",
                                                task_active=True))
        for text in ("Actually, go to the door and wave instead", "Skip this stop",
                     "I have changed my mind, remain right where you are",
                     "Add the screen before the door", "Include the window after the board",
                     "Replace the bookshelf with the screen", "Remove the door from the route",
                     "Change of plans", "Go to the door instead", "Cancel the trip"):
            with self.subTest(text=text):
                self.assertTrue(addressed_interruption(text, outgoing, task_active=True))
                self.assertFalse(addressed_interruption(text, outgoing))
                self.assertFalse(addressed_interruption(text, text, task_active=True))
        for text in ("Go to the door", "If you go to the door instead", "Yes", "Resume",
                     "Don't add the board after the screen", "If you add the door after the board",
                     '"Actually go to the door"', "Actually don't go to the door"):
            self.assertFalse(addressed_interruption(text, outgoing, task_active=True))

    def test_short_followups_reach_classroom_even_during_a_reply(self):
        for phrase in ("why", "repeat that", "explain that again"):
            c = fake_controller()
            c.aktobe = True
            c.last_robot_speech_time = 9.9
            c.last_utterance = "The sky looks blue because light scatters in the atmosphere."
            c.robot_speech_suppression_duration_s = 4
            c.speaker.isSpeaking.return_value = True
            c.room = MagicMock(current=None, queue=[], proposed=(), waiting_image=False, saved=None)
            c.room.drive.key = None
            c.dispatch_spoken_text("Tulpar, " + phrase)
            c.speaker.stop.assert_called_once()
            c.room.handle.assert_called_once_with(phrase, alternative="", semantic=False)

    def test_named_edit_can_interrupt_a_pause_announcement(self):
        c = fake_controller()
        c.aktobe = True
        c.last_robot_speech_time = 9.9
        c.last_utterance = "I've paused. Please repeat your request or say resume."
        c.robot_speech_suppression_duration_s = 4
        c.speaker.isSpeaking.return_value = True
        c.room = MagicMock(current=None, queue=[], proposed=(), waiting_image=False, saved=object())
        c.room.drive.key = None
        c.dispatch_spoken_text(controller_module.SpeechTurn("Replace the door with the board"))
        c.speaker.stop.assert_called_once()
        c.room.handle.assert_called_once_with("Replace the door with the board", alternative="", semantic=True)

    def test_only_a_fresh_addressed_request_can_interrupt(self):
        outgoing = "How many chairs are in this room? I can count them."
        for text in (
            "How many chairs are in this room?",
            "Tulpar, how many chairs are in this room?",
            "Tulpar, turn off emergency stop",
            "Tulpar, continue what you were doing before",
            "Tulpar, yes go ahead",
        ):
            self.assertFalse(addressed_interruption(text, outgoing))
        self.assertTrue(addressed_interruption("Tulpar, what's on the screen right now?", outgoing))
        self.assertTrue(addressed_interruption("Tolpar, could you count the chairs?", outgoing))
        self.assertTrue(addressed_interruption("Hey robot, what's on the screen right now?", outgoing))

    @patch.object(controller_module, "draw_visor", lambda *args, **kwargs: None)
    def test_response_shares_one_event_and_separates_dispatch_from_onset(self):
        c = fake_controller()
        c.say("Hello there.")
        record = c.interaction.active
        self.assertIsNotNone(record)
        self.assertEqual(
            set(record["dispatch"]), {"face", "arm", "gaze", "speech"}
        )
        self.assertEqual(record["onset"], {})
        started = [kw for args, kw in c.events if args == ("interaction", "started")]
        self.assertEqual(len(started), 1)
        dispatched = [
            kw for args, kw in c.events
            if args == ("interaction_channel", "dispatched")
        ]
        self.assertEqual(
            {kw["channel"] for kw in dispatched}, {"face", "arm", "gaze", "speech"}
        )
        # Later measured signals carry separate latencies.
        c.robot.getTime = lambda: 10.12
        c.draw_face("happy", 10.12)
        c.robot.getTime = lambda: 10.14
        c._observe_interaction(
            "observe_joints", (0.08, 0.0, 0.62, 0.54, 0.0, 0.0), 10.14
        )
        c.robot.getTime = lambda: 10.20
        c._observe_interaction("observe_speaker", True, 10.20)
        onsets = [
            kw for args, kw in c.events
            if args == ("interaction_channel", "onset")
        ]
        by_channel = {kw["channel"]: kw for kw in onsets}
        self.assertEqual(set(by_channel), {"face", "gaze", "arm", "speech"})
        self.assertAlmostEqual(by_channel["face"]["latency_s"], 0.12)
        self.assertAlmostEqual(by_channel["speech"]["latency_s"], 0.20)
        summary = c.interaction.tick(10.5)
        self.assertEqual(summary["reason"], "completed")
        self.assertIsNone(c.interaction.tick(16.1))
        self.assertTrue(summary["within_response_2s"])
        self.assertAlmostEqual(summary["onset_spread_s"], 0.08)

    def test_cancel_travel_while_the_robot_announces_a_route(self):
        c = fake_controller()
        c.aktobe = True
        c.stop = MagicMock()
        c.room = MagicMock()
        c.last_robot_speech_time = 9.99
        c.robot_speech_suppression_duration_s = 4
        c.last_utterance = "Heading to the door."
        c.dispatch_spoken_text("Do not go to the door")
        c.stop.assert_called_once_with("travel_cancelled")
        c.dispatch_spoken_text("Go to the door")
        c.room.handle.assert_not_called()

    def test_classroom_greeting_before_room_is_constructed(self):
        c = fake_controller()
        c.aktobe = True
        c.say("Ready.")
        c.speaker.speak.assert_called_once_with("Ready.", 1.0)

    def test_speech_falls_back_once_and_never_repeats_markup_to_the_listener(self):
        c = fake_controller()
        c.aktobe = True
        c.speaker.speak.side_effect = [ValueError("unsupported"), None, None]
        c.say("It is 3 m away.")
        self.assertIn("<prosody", c.speaker.speak.call_args_list[0].args[0])
        self.assertEqual(c.last_utterance, "It is 3 metres away.")
        c.speaker.speak.assert_called_with(c.last_utterance, 1.0)
        c.say("Is it 4 m away?")
        c.speaker.speak.assert_called_with("Is it 4 metres away?", 1.0)

    def test_speech_respects_explicit_gaze(self):
        c = fake_controller()
        c.cancel_pending_dialogue = MagicMock()
        for direction, angles in HeadMotion.AIM.items():
            c.dispatch_spoken_text("look " + direction, keyboard=True)
            self.assertEqual(c.head_motion.aim, (angles, 13.5))
        c.finish_interaction("trial_end")
        c.finish_interaction("trial_end")
        ids = lambda state: [kw["interaction_id"] for args, kw in c.events
                             if args == ("interaction", state)]
        self.assertEqual(ids("started"), list(range(1, 6)))
        self.assertEqual(ids("started"), ids("completed"))

    @patch.object(controller_module, "draw_visor", lambda *args, **kwargs: None)
    def test_idle_refresh_is_not_a_response(self):
        c = fake_controller()
        c.head_motion.look("forward", 10)
        c.draw_face("neutral", 10)
        c.say("Testing")
        c.draw_face("neutral", 10.1)
        self.assertNotIn("face", c.interaction.active["onset"])
        c.last_speaker_playback_state = True
        c.draw_face("neutral", 10.2)
        self.assertIn("face", c.interaction.active["onset"])

    def test_new_emotion_supersedes_previous_interaction(self):
        c = fake_controller()
        c._interaction_dispatch("face", signature=c.display_signature)
        first = c.interaction.active
        c.robot.getTime = lambda: 10.4
        c._interaction_dispatch("face", signature=c.display_signature)
        second = c.interaction.active
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(len(c.interaction.recent), 1)
        self.assertEqual(c.interaction.recent[0]["reason"], "superseded")

    def test_recovery_cue_and_neutral_return(self):
        c = fake_controller()
        c.set_emotion = MagicMock()
        c.say = MagicMock()
        c._interaction_dispatch = MagicMock()
        c.recover("sensor_fault", "I lost a sensor reading. I've stopped.")
        c.set_emotion.assert_called_once_with("surprised")
        c.say.assert_called_once_with(
            "I lost a sensor reading. I've stopped.", utterance_type="recovery"
        )
        self.assertEqual(c.head_motion.gesture[0], "shake")
        self.assertEqual(c.recovery_emotion, "surprised")
        self.assertEqual(c.recovery_until, 12.0)
        cues = [kw for args, kw in c.events if args == ("recovery", "cue")]
        self.assertEqual(cues[0]["reason"], "sensor_fault")
        self.assertEqual(cues[0]["gesture"], "shake")

        # A recovery emotion returns to neutral after the cue expires.
        c = fake_controller()
        c.robot.getTime = lambda: 12.1
        c.emotion = "thinking"
        c.recovery_emotion = "thinking"
        c.recovery_until = 12.0
        c.pose_locked = False
        c.dialogue_pending_epoch = None
        c.pose_motors = [MagicMock() for _ in range(6)]
        c.pose_sensors = [
            types.SimpleNamespace(getValue=lambda: 0.0) for _ in range(6)
        ]
        c.set_emotion = MagicMock()
        c.update_body_motion()
        c.set_emotion.assert_called_once_with("neutral")
        self.assertIsNone(c.recovery_until)
        self.assertIn(
            ("recovery", "neutral"),
            [args for args, _ in c.events],
        )

    def test_stop_cancels_model_wait_and_interrupts_speech(self):
        c = fake_controller()
        c.clarify_until = 20.0
        c.dialogue_epoch = 3
        c.dialogue_pending_epoch = 3
        c.dialogue_requests = Queue()
        c.dialogue_requests.put(("pending",))
        c.head_motion.signal("nod", 10.0)
        c.approach_motion_started = True
        c.command_received_at = 9.5
        c.last_stop_reason = None
        c.last_stop_had_motion = False
        c.stop_detector = types.SimpleNamespace(stable_count=2)
        c.track_sensors = [types.SimpleNamespace(getValue=lambda: 0.0) for _ in range(4)]
        c.pending_stop_time = None
        c.pending_movement_response_start = 9.6
        c.pending_greeting_response_start = 9.6
        c.target = (1.0, 2.0)
        c.active_target_id = "scene-screen"
        c.pending_scene_target_search = {"x": 1}
        c.tracks = MagicMock()
        c.draw_face = MagicMock(side_effect=lambda e: setattr(c, "display_signature", e))
        c.say = MagicMock(wraps=TulparController.say.__get__(c))
        c.stop()
        c.tracks.assert_called_once_with(0.0, 0.0)
        self.assertEqual(c.dialogue_epoch, 4)
        self.assertIsNone(c.dialogue_pending_epoch)
        self.assertTrue(c.dialogue_requests.empty())
        self.assertIsNone(c.clarify_until)
        self.assertIsNone(c.head_motion.gesture)
        c.speaker.stop.assert_called_once_with()
        c.speaker.speak.assert_called_once_with("Stopped.", 1.0)
        c.draw_face.assert_called_once_with("surprised")
        self.assertIsNone(c.action)
        self.assertEqual(c.pending_stop_time, 9.5)

    def test_tabletop_lock_keeps_tracks_zero(self):
        c = fake_controller()
        c.mode = "tabletop"
        c.left_tracks = [MagicMock(), MagicMock()]
        c.right_tracks = [MagicMock(), MagicMock()]
        c.tracks(1.2, 1.2)
        for motor in (*c.left_tracks, *c.right_tracks):
            motor.setVelocity.assert_called_once_with(0.0)


if __name__ == "__main__":
    unittest.main()
