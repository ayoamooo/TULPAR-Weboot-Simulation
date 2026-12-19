import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from core.dialogue import InteractionResponse


ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_PATH = ROOT / "controllers" / "tulpar_controller" / "tulpar_controller.py"


def load_controller_class():
    webots_api = types.ModuleType("controller")
    webots_api.Supervisor = object
    webots_api.Keyboard = object
    module_name = "_tulpar_controller_failure_test"
    spec = importlib.util.spec_from_file_location(module_name, CONTROLLER_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"controller": webots_api}):
        spec.loader.exec_module(module)
    return module


controller_module = load_controller_class()
TulparController = controller_module.TulparController


class FakeMotor:
    def __init__(self):
        self.positions = []

    def setPosition(self, position):
        self.positions.append(position)


class FakeRecorder:
    current = types.SimpleNamespace(trial_id="T01")

    def finish(self, outcome, time_s):
        self.current = None
        return {
            "trial_id": "T01",
            "duration_s": "2.000",
        }


class ControllerTrialFailureTests(unittest.TestCase):
    def test_emergency_stop_freezes_six_measured_positions_until_release(self):
        c = TulparController.__new__(TulparController)
        c.head_motion = controller_module.HeadMotion()
        c.gestures = controller_module.GestureMotion()
        c.robot = types.SimpleNamespace(getTime=lambda: 7.)
        c.emotion = "angry"
        c.action = None
        c.dialogue_pending_epoch = None
        c.last_speaker_playback_state = True
        c.pose_locked = False
        c.emergency_stop = True
        actual = (.18, -.09, .54, -.48, -.24, .93)
        c.pose_motors = [FakeMotor() for _ in actual]
        c.pose_sensors = [types.SimpleNamespace(getValue=lambda v=v: v) for v in actual]
        c.update_body_motion()
        c.robot.getTime = lambda: 7.032
        c.pose_sensors = [types.SimpleNamespace(getValue=lambda: .1) for _ in actual]
        c.update_body_motion()
        for motor, expected in zip(c.pose_motors, actual):
            self.assertEqual(motor.positions, [expected, expected])
        c.emergency_stop = False
        c.robot.getTime = lambda: 7.064
        c.update_body_motion()
        self.assertFalse(c.pose_locked)
        self.assertNotEqual(tuple(m.positions[-1] for m in c.pose_motors), actual)

    def test_head_commands_cannot_steal_the_camera_during_navigation(self):
        c = TulparController.__new__(TulparController)
        c.mode = "floor"
        c.emergency_stop = False
        c.last_robot_speech_time = None
        c.robot = types.SimpleNamespace(getTime=lambda: 7.)
        c.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        c.say = lambda message: None
        c.head_motion = controller_module.HeadMotion()
        for action in ("approach", "search_target"):
            c.action = action
            c.dispatch_spoken_text("look right")
            c.dispatch_spoken_text("nod")
            self.assertIsNone(c.head_motion.aim)
            self.assertIsNone(c.head_motion.gesture)
            self.assertEqual(c.action, action)

    def test_clarification_is_single_use_and_requires_recent_request(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.action = None
        controller.last_robot_speech_time = None
        controller.robot = types.SimpleNamespace(getTime=lambda: 7.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        controller.log = controller.say = controller.set_emotion = lambda *a, **kw: None
        targets = []
        controller.handle_natural_object_request = lambda text, result: targets.append(result.target_id)
        controller.dispatch_spoken_text("Could you move to the marker?")
        self.assertEqual(targets, [])
        controller.dispatch_spoken_text("The purple one please.")
        self.assertEqual(targets, ["target-B"])
        self.assertIsNone(controller.clarify_until)
        controller.dispatch_spoken_text("Go to that one.")
        controller.robot.getTime = lambda: 31.0
        controller.dialogue_history = []
        controller.dialogue_requests = types.SimpleNamespace(put_nowait=lambda request: None)
        controller.dispatch_spoken_text("The bench")
        self.assertEqual(targets, ["target-B"])

    def test_status_uses_current_pose_and_registered_target(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.action = "approach"
        controller.gps = types.SimpleNamespace(getValues=lambda: [1, 2, 0])
        controller.target = (4, 6)
        controller.active_target_id = "target-B"
        status = controller.describe_scene("status")
        self.assertIn("purple marker", status)
        self.assertIn("5.0 metres", status)

    def test_overlapping_ambient_utterance_does_not_invalidate_pending_dialogue(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 3
        controller.dialogue_pending_epoch = 3
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        controller.last_robot_speech_time = None
        controller.cancel_pending_dialogue = lambda: self.fail(
            "An overlapping utterance must not discard the in-flight reply"
        )
        controller.set_emotion = lambda *_: self.fail(
            "An overlapping utterance must not reset the response state"
        )
        controller.log_events = []
        controller.log = lambda *args, **kwargs: controller.log_events.append(args)
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=lambda *_: self.fail("A second model request must not be queued")
        )

        controller.dispatch_spoken_text("Tulpar, are you listening?")

        self.assertEqual(controller.dialogue_pending_epoch, 3)
        self.assertIn(("local_dialogue", "busy_utterance_ignored"), controller.log_events)

    def test_stop_cancels_pending_dialogue_before_dispatch(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 3
        controller.dialogue_pending_epoch = 3
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        controller.last_robot_speech_time = None
        controller.last_utterance = None
        controller.commands = []

        def cancel_dialogue():
            controller.dialogue_epoch += 1
            controller.dialogue_pending_epoch = None

        controller.cancel_pending_dialogue = cancel_dialogue
        controller._cancel_scene_search_for_new_command = lambda: None
        controller.command = controller.commands.append

        controller.dispatch_spoken_text("Stop.")

        self.assertEqual(controller.dialogue_epoch, 4)
        self.assertIsNone(controller.dialogue_pending_epoch)
        self.assertEqual(controller.commands, ["stop"])

    def test_explicit_scene_navigation_bypasses_model_queue(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 0
        controller.cancel_pending_dialogue = lambda: None
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        controller.last_robot_speech_time = None
        controller.navigation_requests = []
        controller.handle_natural_object_request = (
            lambda transcript, result:
            controller.navigation_requests.append((transcript, result.target_id))
        )
        controller.dialogue_requests = types.SimpleNamespace(put_nowait=lambda *_: self.fail("LLM queued"))
        controller.dispatch_spoken_text("Go to the potted plant.")
        self.assertEqual(controller.navigation_requests, [("Go to the potted plant.", "scene-plant")])

    def test_robot_speech_echo_is_ignored_but_stop_still_dispatches(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 0
        controller.cancel_pending_dialogue = lambda: None
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: True)
        controller.last_robot_speech_time = 4.0
        controller.robot_speech_guard_duration_s = 3.0
        controller.events = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.commands = []
        controller.command = controller.commands.append
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=lambda *_: self.fail("Echo reached the dialogue model")
        )

        controller.dispatch_spoken_text("Go to the potted plant.")
        self.assertIn(("spoken_text", "ignored_during_robot_speech"), controller.events)

        controller.dispatch_spoken_text("Stop.")
        self.assertEqual(controller.commands, ["stop"])

    def test_unaddressed_speech_is_sent_to_local_conversation(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: False)
        controller.last_robot_speech_time = None
        controller.dialogue_epoch = 0
        controller.dialogue_pending_epoch = None
        controller.dialogue_history = []
        controller.requests = []
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=controller.requests.append
        )
        controller.action = None
        controller.cancel_pending_dialogue = lambda: None
        controller._cancel_scene_search_for_new_command = lambda: None
        controller.emotions = []
        controller.set_emotion = controller.emotions.append
        controller.log = lambda *_args, **_kwargs: None

        controller.dispatch_spoken_text("What can you do?")

        self.assertEqual(controller.requests[0][1], "What can you do?")
        self.assertIn("stationary in floor mode", controller.requests[0][3])
        self.assertIn("fresh camera frame", controller.requests[0][3])
        self.assertEqual(controller.emotions, ["thinking"])

    def test_stale_speaker_status_does_not_block_commands_forever(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 0
        controller.cancel_pending_dialogue = lambda: None
        controller.robot = types.SimpleNamespace(getTime=lambda: 5.0)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: True)
        controller.last_robot_speech_time = 4.0
        controller.robot_speech_guard_duration_s = 0.8
        controller.navigation_requests = []
        controller.handle_natural_object_request = (
            lambda transcript, result:
            controller.navigation_requests.append((transcript, result.target_id))
        )
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=lambda *_: self.fail("Named navigation was sent to the dialogue model")
        )

        controller.dispatch_spoken_text("Go to the potted plant.")

        self.assertEqual(
            controller.navigation_requests,
            [("Go to the potted plant.", "scene-plant")],
        )

    def test_echo_tail_is_suppressed_after_playback_estimate_ends(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 0
        controller.cancel_pending_dialogue = lambda: None
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        # Webots may continue reporting True after playback; the estimated
        # speech duration has elapsed, but the acoustic tail is still active.
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: True)
        controller.last_robot_speech_time = 1.0
        controller.robot_speech_guard_duration_s = 2.0
        controller.robot_speech_suppression_duration_s = 3.5
        controller.events = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.navigation_requests = []
        controller.handle_natural_object_request = (
            lambda transcript, result:
            controller.navigation_requests.append((transcript, result.target_id))
        )
        controller.commands = []
        controller.command = controller.commands.append
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=lambda *_: self.fail("Echo reached the dialogue model")
        )

        controller.dispatch_spoken_text("Go to the potted plant.")
        controller.dispatch_spoken_text("Stop.")

        self.assertIn(("spoken_text", "ignored_during_robot_speech"), controller.events)
        self.assertEqual(controller.navigation_requests, [])
        self.assertEqual(controller.commands, ["stop"])

    def test_command_is_accepted_after_robot_speech_tail_expires(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.dialogue_epoch = 0
        controller.cancel_pending_dialogue = lambda: None
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.6)
        controller.speaker = types.SimpleNamespace(isSpeaking=lambda: True)
        controller.last_robot_speech_time = 1.0
        controller.robot_speech_guard_duration_s = 2.0
        controller.robot_speech_suppression_duration_s = 3.5
        controller.navigation_requests = []
        controller.handle_natural_object_request = (
            lambda transcript, result:
            controller.navigation_requests.append((transcript, result.target_id))
        )
        controller.dialogue_requests = types.SimpleNamespace(
            put_nowait=lambda *_: self.fail("Named navigation was sent to the dialogue model")
        )

        controller.dispatch_spoken_text("Go to the potted plant.")

        self.assertEqual(
            controller.navigation_requests,
            [("Go to the potted plant.", "scene-plant")],
        )

    def test_scene_search_turns_in_place_until_a_fresh_target_is_visible(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.command_received_at = 3.0
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.set_emotion = lambda *_: None
        controller.say = lambda *_: None
        controller.events = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.tracks_commands = []
        controller.tracks = lambda left, right: controller.tracks_commands.append((left, right))
        controller.action = None
        controller.target = None
        controller.approach_motion_started = False
        controller.last_recognition_time = None
        controller.latest_recognition = {}
        controller.handle_natural_object_request = lambda transcript, result: self.fail(
            "Target should not be approached before a fresh recognition"
        )
        result = InteractionResponse("Moving to the bench.", "thinking", "move_to_object", "scene-bench")

        controller.start_scene_target_search("Drive to the bench.", result)
        controller.update_scene_target_search()

        self.assertEqual(controller.action, "search_target")
        self.assertEqual(controller.tracks_commands, [(-controller_module.TURN_SPEED, controller_module.TURN_SPEED)])
        self.assertIn(("object_search", "started"), controller.events)

    def test_scene_search_stops_and_rechecks_target_when_freshly_recognised(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.command_received_at = None
        controller.robot = types.SimpleNamespace(getTime=lambda: 4.0)
        controller.set_emotion = lambda *_: None
        controller.say = lambda *_: None
        controller.events = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.tracks_commands = []
        controller.tracks = lambda left, right: controller.tracks_commands.append((left, right))
        controller.action = "search_target"
        controller.pending_scene_target_search = {
            "transcript": "Drive to the bench.",
            "result": InteractionResponse("Moving to the bench.", "thinking", "move_to_object", "scene-bench"),
            "started_at": 3.0,
            "command_received_at": 2.8,
        }
        controller.latest_recognition = {"scene-bench": (320.0, 200.0)}
        controller.last_recognition_time = 3.9
        resumed = []
        controller.handle_natural_object_request = lambda transcript, result: resumed.append(
            (transcript, result.target_id)
        )

        controller.update_scene_target_search()

        self.assertEqual(controller.tracks_commands, [(0.0, 0.0)])
        self.assertIsNone(controller.pending_scene_target_search)
        self.assertIsNone(controller.action)
        self.assertEqual(resumed, [("Drive to the bench.", "scene-bench")])
        self.assertIsNone(controller.command_received_at)

    def test_scene_search_timeout_brakes_and_reports_not_found(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.robot = types.SimpleNamespace(getTime=lambda: 11.0)
        controller.set_emotion = lambda emotion: setattr(controller, "emotion", emotion)
        controller.say_messages = []
        controller.say = controller.say_messages.append
        controller.events = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.tracks_commands = []
        controller.tracks = lambda left, right: controller.tracks_commands.append((left, right))
        controller.action = "search_target"
        controller.pending_scene_target_search = {
            "transcript": "Drive to the bench.",
            "result": InteractionResponse("Moving to the bench.", "thinking", "move_to_object", "scene-bench"),
            "started_at": 0.9,
        }
        controller.latest_recognition = {}
        controller.last_recognition_time = 10.9

        controller.update_scene_target_search()

        self.assertEqual(controller.tracks_commands, [(0.0, 0.0)])
        self.assertIsNone(controller.pending_scene_target_search)
        self.assertIsNone(controller.action)
        self.assertEqual(controller.emotion, "sad")
        self.assertEqual(len(controller.say_messages), 1)
        self.assertIn(("object_search", "timed_out"), controller.events)

    def test_approach_starts_with_a_spoken_response_and_face_state(self):
        controller = TulparController.__new__(TulparController)
        controller.mode = "floor"
        controller.emergency_stop = False
        controller.range_fault_injected = False
        controller.range_retry_announced = False
        controller.range_sensor = types.SimpleNamespace(getValue=lambda: 1.0)
        controller.range_safety = types.SimpleNamespace(
            evaluate=lambda *args, **kwargs: types.SimpleNamespace(status="clear")
        )
        controller.command_received_at = 1.0
        controller.robot = types.SimpleNamespace(getTime=lambda: 1.1)
        controller.events = []
        controller.emotions = []
        controller.spoken = []
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.set_emotion = controller.emotions.append
        controller.say = lambda message, **kwargs: controller.spoken.append(message)

        controller.begin_approach((1.0, 2.0), "come_to_me")

        self.assertEqual(controller.action, "approach")
        self.assertEqual(controller.emotions, ["thinking"])
        self.assertEqual(controller.spoken, ["Coming to you."])

    def test_stop_coordinates_face_voice_and_drive_stop(self):
        controller = TulparController.__new__(TulparController)
        controller.approach_motion_started = True
        controller.command_received_at = 2.0
        controller.robot = types.SimpleNamespace(getTime=lambda: 2.1)
        controller.stop_detector = types.SimpleNamespace(stable_count=2)
        controller.track_commands = []
        controller.events = []
        controller.faces = []
        controller.spoken = []
        controller.tracks = lambda left, right: controller.track_commands.append((left, right))
        controller.log = lambda *args, **kwargs: controller.events.append(args)
        controller.draw_face = controller.faces.append
        controller.say = lambda message, **kwargs: controller.spoken.append(message)

        controller.stop()

        self.assertEqual(controller.track_commands, [(0.0, 0.0)])
        self.assertEqual(controller.faces, ["surprised"])
        self.assertEqual(controller.spoken, ["Stopped."])
        self.assertIn(("stop", "commanded"), controller.events)
        self.assertIn(("face_display", "emotion_started"), controller.events)

    def test_fail_cancels_motion_and_wave_before_recording_result(self):
        controller = TulparController.__new__(TulparController)
        controller.trial_recorder = FakeRecorder()
        controller.trial_scenario_success = False
        controller.robot = types.SimpleNamespace(getTime=lambda: 3.0)
        controller.left_arm = FakeMotor()
        controller.right_arm = FakeMotor()
        controller.action = "approach"
        controller.target = (1.0, 2.0)
        controller.approach_motion_started = True
        controller.pending_movement_response_start = 1.0
        controller.pending_greeting_response_start = 1.0
        controller.pending_stop_time = 1.5
        controller.wave_phase = 0.8
        controller.track_commands = []
        controller.events = []
        controller.faces = []
        controller.tracks = lambda left, right: controller.track_commands.append((left, right))
        controller.draw_face = lambda emotion: controller.faces.append(emotion)
        controller.say = lambda *args, **kwargs: None
        controller.log = lambda *args, **kwargs: controller.events.append(args)

        controller.finish_trial("fail")

        self.assertEqual(controller.track_commands, [(0.0, 0.0)])
        self.assertIsNone(controller.action)
        self.assertIsNone(controller.target)
        self.assertFalse(controller.approach_motion_started)
        self.assertIsNone(controller.pending_movement_response_start)
        self.assertIsNone(controller.pending_greeting_response_start)
        self.assertIsNone(controller.pending_stop_time)
        self.assertEqual(controller.wave_phase, 0.0)
        self.assertEqual(controller.left_arm.positions, [0.0])
        self.assertEqual(controller.right_arm.positions, [0.0])
        self.assertEqual(controller.faces, ["neutral"])
        self.assertIn(("trial", "failed_behaviour_cancelled"), controller.events)
        self.assertIn(("trial", "result_recorded"), controller.events)


if __name__ == "__main__":
    unittest.main()
