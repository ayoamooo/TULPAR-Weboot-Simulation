"""Controller for the interactive TULPAR Webots simulation."""

from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread
import json
import math
import os
import sys
import time
from uuid import uuid4

from controller import Supervisor, Keyboard

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.command_policy import (
    CommandDecision,
    allow_action,
    named_destination,
    parse_spoken_command,
    strip_conversation_wake_word,
)
from core.diagnostics import format_status_event
from core.classroom import Classroom, Request as ClassroomRequest
from core.room_memory import place_name
from core.classroom_plan import cancels_travel, room_count_query
from core.free_speech import SpeechTurn, UnclearSpeech
from core.speech_timing import AddressCue, TimedTranscript
from core.dialogue import (
    DialogueError,
    ModelTurn,
    generate_local_interaction,
    scene_navigation_interaction,
    warm_local_dialogue,
    warm_local_vision,
)
from core.gestures import GestureMotion, Presentation
from core.prosody import phrase
from core.head_motion import HeadMotion
from core.interaction import InteractionRecorder, JOINT_NAMES
from core.voice_feedback import accent_at, accent_cues, aperture_at, speech_cues
from core.visor import draw_visor, status_light
from core.visual_text import panel_reader_available
from core.microphone import VoskMicrophone, resolve_vosk_model_path
from core.navigation import approach_command
from core.pointing import (
    ImagePoint,
    recognized_world_target,
    select_pointed_target,
    update_selection_success,
)
from core.range_safety import RangeSafetyMonitor
from core.scene_targets import (
    SCENE_TARGETS,
    TARGET_SEARCH_TIMEOUT_S,
    approach_standoff_distance,
    target_search_state,
    validate_scene_navigation,
)
from core.stop_measurement import WheelStopDetector
from core.trial_recorder import TrialRecorder
from core.showcase import Showcase
from core.voice_feedback import (
    addressed_interruption,
    estimate_robot_speech_duration_s,
    format_recent_transcript,
    should_suppress_during_robot_speech,
)
from core.viewpoint import AKTOBE_VIEWS, classroom_follow, look_at_orientation, portrait_view


TIME_STEP = 32
APPROACH_DISTANCE = 0.50
MAX_RECOGNITION_AGE = 1.25
MAX_SPEED = 3.0
TURN_SPEED = 1.7
ARRIVAL_TOLERANCE = 0.08
FLOOR_START = [-1.7, -1.1, 0.07]
TABLETOP_START = [-2.45, -1.65, 0.575]


class TulparController:
    aktobe = False
    floor_start = FLOOR_START
    tabletop_start = TABLETOP_START

    def __init__(self):
        self.robot = Supervisor()
        self.aktobe = self.robot.getFromDef("AKTOBE_CLASSROOM") is not None
        if self.aktobe:
            # Overlap loading the weights with device setup and ASR startup.
            # A slow speculative request must never hold the dialogue queue.
            if os.getenv("TULPAR_LAUNCH_PRELOAD") != "1":
                Thread(target=warm_local_dialogue, name="tulpar-dialogue-load", daemon=True).start()
            self.floor_start = [1.21, 0.0, 0.07]
            self.tabletop_start = [2.65, -2.33, 0.85]
        self.session_id = uuid4().hex
        self.evaluation = None
        self.evaluation_profile = "" if self.aktobe else os.environ.get("TULPAR_EVALUATION", "").strip()
        self.keyboard = Keyboard()
        self.keyboard.enable(TIME_STEP)
        self.last_keyboard_key = -1
        self.left_tracks = [
            self.robot.getDevice("left front track motor"),
            self.robot.getDevice("left rear track motor"),
        ]
        self.right_tracks = [
            self.robot.getDevice("right front track motor"),
            self.robot.getDevice("right rear track motor"),
        ]
        self.track_sensors = [
            self.robot.getDevice("left front track sensor"),
            self.robot.getDevice("left rear track sensor"),
            self.robot.getDevice("right front track sensor"),
            self.robot.getDevice("right rear track sensor"),
        ]
        self.left_arm = self.robot.getDevice("left shoulder")
        self.right_arm = self.robot.getDevice("right shoulder")
        self.head_motion = HeadMotion(natural_cues=self.aktobe)
        self.gestures = GestureMotion(natural_cues=self.aktobe)
        self.expressive_until = None
        self.speech_accents = ()
        self.interaction = InteractionRecorder()
        self.measured_joints = None
        self.display_signature = ""
        self.current_wheel_speed = 0.0
        self.recovery_until = None
        self.recovery_emotion = None
        self.pose_motors = (self.robot.getDevice("neck yaw"), self.robot.getDevice("neck pitch"),
                            self.left_arm, self.right_arm,
                            self.robot.getDevice("left wrist"), self.robot.getDevice("right wrist"))
        self.pose_sensors = tuple(motor.getPositionSensor() for motor in self.pose_motors)
        for sensor in self.pose_sensors:
            sensor.enable(TIME_STEP)
        self.pose_locked = False
        self.gps = self.robot.getDevice("gps")
        self.imu = self.robot.getDevice("imu")
        self.range_sensor = self.robot.getDevice("front range sensor")
        self.speaker = self.robot.getDevice("speaker")
        self.face = self.robot.getDevice("face display")
        self.chest_light = self.robot.getDevice("chest light")
        self.last_light = None
        self.camera = self.robot.getDevice("robot camera")
        self.scene_target_nodes = {
            target_id: self.robot.getFromDef(target["def_name"])
            for target_id, target in SCENE_TARGETS.items()
        }
        self.marker_nodes = {
            target_id: self.scene_target_nodes[target_id]
            for target_id in ("target-A", "target-B")
        }
        self.operator_node = self.robot.getFromDef("OPERATOR")
        self.pointing_nodes = {
            "operator-shoulder": self.robot.getFromDef("OPERATOR_SHOULDER"),
            "operator-fingertip": self.robot.getFromDef("OPERATOR_FINGERTIP"),
        }
        self.latest_recognition = {}
        self.last_recognised_models = None
        self.last_recognition_time = None
        self.last_recognition_refresh = -1.0
        self.last_selected_marker = None
        self.pointing_pose_ready_time = 0.0
        for device in (self.gps, self.imu, self.range_sensor, self.camera):
            device.enable(TIME_STEP)
        self.recognition_period = 8 * TIME_STEP if self.aktobe else 1000
        self.camera.recognitionEnable(self.recognition_period)
        self.recognition_frame = None
        for sensor in self.track_sensors:
            sensor.enable(TIME_STEP)
        for motor in (*self.left_tracks, *self.right_tracks):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
        self.mode = "floor"
        self.camera_view = "side"
        self.viewpoint_node = self.robot.getFromDef("SCENE_VIEW")
        if self.viewpoint_node is None:
            raise RuntimeError("world must define the SCENE_VIEW Viewpoint")
        self.viewpoint_position = self.viewpoint_node.getField("position")
        self.viewpoint_fov = self.viewpoint_node.getField("fieldOfView")
        self.room_fov = self.viewpoint_fov.getSFFloat()
        self.viewpoint_orientation = self.viewpoint_node.getField("orientation")
        self.self_node = self.robot.getSelf()
        self.translation_field = self.self_node.getField("translation")
        self.rotation_field = self.self_node.getField("rotation")
        # The controller starts in floor mode, so its first pose must be the
        # floor pose too. The saved world model is laid out for the tabletop
        # demonstration; synchronise the physical state before enabling motion.
        self.translation_field.setSFVec3f(self.floor_start)
        self.rotation_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
        self.self_node.resetPhysics()
        self.emergency_stop = False
        self.action = None
        self.target = None
        self.active_target_id = None
        self.pending_scene_target_search = None
        self.clarify_until = None
        self.command_received_at = None
        self.last_utterance = ""
        self.robot_speech_guard_duration_s = 0.
        self.robot_speech_suppression_duration_s = 0.
        self.last_robot_speech_time = None
        self.last_speaker_playback_state = None
        self.last_heard_text = None
        self.last_heard_time = None
        self.pending_movement_response_start = None
        self.pending_greeting_response_start = None
        self.trial_scenario_success = False
        self.trial_target_selection_correct = None
        self.approach_motion_started = False
        self.last_stop_reason = None
        self.last_stop_had_motion = False
        self.stop_detector = WheelStopDetector()
        self.range_safety = RangeSafetyMonitor()
        self.range_fault_injected = False
        self.range_retry_announced = False
        self.pending_stop_time = None
        self.emotion = "neutral"
        self.spoken_face_pending = False
        self.last_face_frame_time = -1.0
        self.display_signature = ""
        self.measured_joints = None
        self.recovery_until = None
        self.recovery_emotion = None
        self.wave_phase = 0.0
        self.event_file = Path(os.environ.get(
            "TULPAR_EVENT_LOG",
            Path(__file__).resolve().parents[2] / "logs" / "tulpar-events.jsonl",
        ))
        self.capture_dir = Path(os.environ["TULPAR_CAPTURE_DIR"]) if os.environ.get("TULPAR_CAPTURE_DIR") else None
        if self.capture_dir:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.auto_demo = not self.aktobe and (
            os.environ.get("TULPAR_AUTO_DEMO") == "1" or self.robot.getWorldPath().endswith("tulpar_showcase.wbt")
        )
        if self.auto_demo and self.capture_dir is None:
            self.capture_dir = PROJECT_ROOT / "logs" / "showcase"
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.auto_demo_stage = 0
        self.auto_demo_started_at = None
        self.trial_recorder = TrialRecorder(
            Path(__file__).resolve().parents[2] / "logs" / "technical-trial-results.csv"
        )
        self.event_file.parent.mkdir(exist_ok=True, parents=True)
        if os.name == "nt":
            try:
                accepted = self.speaker.setEngine("microsoft")
                self.log(
                    "voice_output", "engine_configured",
                    engine=self.speaker.getEngine(), accepted=accepted,
                )
            except Exception as error:
                self.log("voice_output", "engine_configuration_failed", detail=str(error))
        self.transcripts = Queue()
        self.voice_errors = Queue()
        self.voice_quality = Queue()
        self.voice_turn = self.voice_pending = self.voice_playback = None
        self.last_robot_speech_wall = None
        self.last_voice_retry = float("-inf")
        self.dialogue_epoch = 0
        self.active_inference = None
        self.dialogue_pending_epoch = None
        self.dialogue_history = []  # transient conversation context; never written to logs
        self.dialogue_requests = Queue(maxsize=1)
        self.dialogue_results = Queue()
        self.dialogue_worker = Thread(target=self._dialogue_loop, name="tulpar-dialogue", daemon=True)
        self.dialogue_worker.start()
        self.voice_listener = None
        self.voice_input_active = False
        self.capture_phase = None
        model_path = resolve_vosk_model_path(
            os.environ.get("TULPAR_VOSK_MODEL"), PROJECT_ROOT
        )
        if self.evaluation_profile:
            from core.evaluation import SyntheticEvaluation

            try:
                if self.auto_demo or not model_path:
                    raise ValueError("Evaluation requires an interactive world and Vosk.")
                self.evaluation = SyntheticEvaluation(self, model_path, self.evaluation_profile, PROJECT_ROOT)
            except Exception as error:
                print(f"TULPAR evaluation setup failed: {error}", flush=True)
                self.robot.simulationQuit(1)
                raise
        elif model_path:
            try:
                self.voice_listener = VoskMicrophone(
                    model_path,
                    self.transcripts.put,
                    self.voice_errors.put,
                    time_responses=self.aktobe,
                    on_address=self.transcripts.put if self.aktobe else None,
                    read_only_query=room_count_query if self.aktobe else None,
                    free_speech_root=(PROJECT_ROOT if self.aktobe and
                                      os.getenv("TULPAR_ASR", "auto") != "vosk" else None),
                    stop_assist=self.aktobe and os.environ.get("TULPAR_STOP_ASSIST", "1") != "0",
                    on_utterance_quality=lambda confidence, accepted: self.voice_quality.put(
                        (confidence, accepted)
                    ),
                )
                if self.aktobe:
                    self.voice_listener.begin()
                    self.capture_phase = "starting"
                    self.log("microphone", "starting")
                else:
                    self.voice_listener.start()
                    self.voice_input_active = True
                    self.log("microphone", "ready")
            except Exception as error:
                self.voice_errors.put(str(error))
        else:
            self.log(
                "microphone", "disabled",
                reason="No Vosk model path is configured and the project-local model is unavailable",
            )
        self.draw_face("neutral")
        if self.auto_demo or self.evaluation:
            self.set_camera_view("side")
        else:
            self.set_camera_view("welcome" if self.aktobe else "portrait")
        if not self.evaluation and not self.capture_phase:
            self.say(
                "TULPAR is ready. Please speak."
                if self.voice_input_active
                else "Voice input could not start. Please check the local voice setup."
                if model_path
                else "Voice input is not configured. Please check the local voice setup."
            )
        self.log("startup", "ready")
        self.showcase = Showcase(self)
        if self.aktobe:
            self.room = Classroom(self)
            from core.classroom_console import ClassroomConsole
            self.console = ClassroomConsole(self)
            from core.telemetry import Instruments
            self.instruments = Instruments()
            self.showcase.overlay_visible = False
        if self.auto_demo:
            self.showcase.start(record=True)

    def prepare_vision(self):
        # Never occupy the single dialogue queue with speculative work.
        if not self.aktobe or self.evaluation_profile or self.auto_demo:
            return
        # A target sign often supplies the complete answer in one exposure.
        # Don't evict the live dialogue model to speculate on a caption.
        if panel_reader_available():
            return
        worker = getattr(self, "_vision_loader", None)
        if worker is None or not worker.is_alive():
            self._vision_loader = Thread(target=warm_local_vision, name="tulpar-vision-load", daemon=True)
            self._vision_loader.start()

    def _dialogue_loop(self):
        """Keep local LLM latency off the Webots motor-control loop."""
        while True:
            request = self.dialogue_requests.get()
            if request is None:
                return
            turn = self.active_inference = ModelTurn()
            try:
                # An interruption can land between dequeue and registration.
                epoch = request.epoch if isinstance(request, ClassroomRequest) else request[0]
                if epoch != self.dialogue_epoch:
                    continue
                with turn.active():
                    self._generate_reply(request)
            finally:
                self.active_inference = None

    def _generate_reply(self, request):
        if isinstance(request, ClassroomRequest):
            try:
                result = request.run()
            except DialogueError:
                result = None
            self.dialogue_results.put(("classroom", request.epoch, request, result))
            return
        epoch, transcript, history, scene_state = request
        try:
            result = generate_local_interaction(
                transcript, history, scene_state=scene_state, classroom=self.aktobe
            )
            self.dialogue_results.put(("ok", epoch, transcript, result))
        except DialogueError as error:
            self.dialogue_results.put(("error", epoch, transcript, str(error)))

    def with_voice_turn(self, timing, call, *args):
        before = self.dialogue_pending_epoch
        self.voice_turn = timing
        try:
            call(*args)
        finally:
            epoch = self.dialogue_pending_epoch
            if self.voice_turn is not None and epoch is not None and epoch != before:
                self.voice_pending = (epoch, self.voice_turn)
            self.voice_turn = None

    def report_unclear_speech(self, timing):
        if timing is None:
            return
        self.log("microphone", "unclear_turn", decoder=timing.decoder)
        if self.emergency_stop:
            return
        recent_tts = self.last_robot_speech_wall
        overlap = (recent_tts is not None and
                   abs(timing.last_voiced_at - recent_tts) < self.robot_speech_suppression_duration_s)
        directed = timing.transcript.addressed
        if overlap and (not directed or any(name in (self.last_utterance or "").lower()
                                            for name in ("robot", "tulpar", "tolpar"))):
            return
        room = self.room
        running = bool(room.current or room.queue or room.drive.key)
        pending = bool(room.proposed or room.waiting_image or self.dialogue_pending_epoch is not None)
        if running or pending:
            if not directed:
                return
            # An unclear interruption can only pause. No later "yes" should
            # accept a stale proposal, and only explicit resume may restart.
            room.cancel(remember=running)
            self.last_voice_retry = time.monotonic()
            prompt = ("I've paused. Please repeat your request or say resume." if running
                      else "I dropped the previous request. Could you repeat the new one?")
            self.with_voice_turn(timing, self.say, prompt, "safety")
            return
        if time.monotonic() - self.last_voice_retry < 5:
            return
        self.last_voice_retry = time.monotonic()
        if timing.transcript.gesture_conflict:
            prompt = ("I heard either 'nod' or 'not'. Please repeat the whole request. "
                      "For the gesture, say 'nod your head'.")
        elif timing.transcript.uncertain_gesture:
            prompt = "I missed that short word. Could you say the whole request?"
        elif timing.transcript.uncertain_ending:
            prompt = "I missed the last word. Could you rephrase the request?"
        else:
            prompt = "I didn't quite catch that. Could you repeat it?"
        self.with_voice_turn(timing, self.say, prompt)

    def release_speech_cues(self):
        """Do not carry a cancelled reply's emphasis into the next turn."""
        self.speech_bearing = self.playback_start = None
        self.speech_cues = self.speech_accents = ()
        if getattr(self, "head_motion", None) is not None:
            self.head_motion.finish_reply()

    def quiet_for_address(self, cue):
        """Stop an overlapping reply early, retaining the guard on the full turn."""
        started = self.last_robot_speech_wall
        if (not self.aktobe or self.emergency_stop or started is None
                or cue.captured_at < started or time.monotonic() - cue.captured_at > .8
                or not self.last_speaker_playback_state):
            return
        words = self.last_utterance.casefold()
        if ("robot" in words or "tulpar" in words or "tolpar" in words):
            return
        self.speaker.stop()
        self.voice_playback = None
        self.last_speaker_playback_state = False
        self.release_speech_cues()
        self.robot_speech_guard_duration_s = 0.0
        self.log("voice_output", "quiet_for_address")

    def sync_capture(self):
        """Update Webots from the control thread, never from the audio worker."""
        previous = getattr(self, "capture_phase", None)
        if previous is None:
            return
        state = self.voice_listener.connection
        if state == previous:
            return
        self.capture_phase = state
        self.voice_input_active = state == "ready"
        self.log("microphone", state)
        if (previous == "starting" and state in ("ready", "failed")
                and not self.last_utterance and not self.action and not self.emergency_stop
                and self.dialogue_pending_epoch is None and self.transcripts.empty()):
            self.say("TULPAR is ready. Please speak." if self.voice_input_active
                     else "I couldn't start the microphone. Press K to type.")

    def process_voice_io(self):
        self.sync_capture()
        now = self.robot.getTime()
        reported_speaking = self.speaker.isSpeaking()
        seconds_since_speech = (
            None if self.last_robot_speech_time is None
            else max(0.0, now - self.last_robot_speech_time)
        )
        speech_estimate_active = (
            seconds_since_speech is not None
            and seconds_since_speech < self.robot_speech_guard_duration_s
        )
        speaker_is_speaking = reported_speaking and speech_estimate_active
        if (self.aktobe and self.last_speaker_playback_state and not reported_speaking
                and seconds_since_speech is not None and seconds_since_speech > .12):
            # The estimate is a fallback for a stuck Webots playback flag.
            # A real falling edge lets a short follow-up through sooner.
            # Keep the acoustic tail and the transcript echo check intact.
            self.robot_speech_suppression_duration_s = min(
                self.robot_speech_suppression_duration_s, seconds_since_speech + .30
            )
            self.robot_speech_guard_duration_s = 0.
        if speaker_is_speaking != self.last_speaker_playback_state:
            self.log(
                "voice_output", "playback_state",
                speaking=speaker_is_speaking,
                reported_speaking=reported_speaking,
                seconds_since_speech=seconds_since_speech,
            )
            self.last_speaker_playback_state = speaker_is_speaking
            if speaker_is_speaking:
                self.playback_start = now
                playback = getattr(self, "voice_playback", None)
                if playback:
                    timing, dispatched_at = playback
                    self.voice_playback = None
                    self.last_voice_timing = timing.measurements(dispatched_at, time.monotonic())
                    self.log("voice_latency", "playback", **self.last_voice_timing)
                self._observe_interaction("observe_speaker", True, now)

        # Present a conversational expression on the first output frame after
        # Webots processes the speech command. Render even if audio failed.
        if getattr(self, "spoken_face_pending", False):
            self.draw_face(self.emotion, now)

        while True:
            try:
                error = self.voice_errors.get_nowait()
            except Empty:
                break
            self.log("microphone", "error", reason="capture_or_setup_error")
            if error.startswith("Microphone input stopped:") and not getattr(self, "capture_phase", None):
                self.voice_input_active = False
                self.log("microphone", "unavailable")
                self.say(
                    "Voice input has stopped. Please restart the simulation after checking the microphone."
                )

        while True:
            try:
                confidence, accepted = self.voice_quality.get_nowait()
            except Empty:
                break
            self.log(
                "microphone", "utterance_quality",
                mean_word_confidence=(
                    None if confidence is None else round(confidence, 3)
                ),
                accepted=accepted,
            )

        while True:
            try:
                transcript = self.transcripts.get_nowait()
            except Empty:
                break
            if getattr(self, "capture_phase", None) and isinstance(transcript, (AddressCue, TimedTranscript)):
                captured = transcript.captured_at if isinstance(transcript, AddressCue) else transcript.last_voiced_at
                if not self.voice_listener.current_capture(captured):
                    # Never revive a partial command from a disconnected device.
                    if isinstance(transcript, AddressCue):
                        continue
                    raw = transcript.transcript
                    value = raw.text if isinstance(raw, SpeechTurn) else raw
                    if not isinstance(value, str) or parse_spoken_command(value).action not in {"stop", "emergency_on"}:
                        continue
            if isinstance(transcript, AddressCue):
                self.quiet_for_address(transcript)
                continue
            timing = transcript if isinstance(transcript, TimedTranscript) else None
            if timing:
                transcript = timing.transcript
            if isinstance(transcript, UnclearSpeech):
                self.report_unclear_speech(timing)
                continue
            heard = transcript.text if isinstance(transcript, SpeechTurn) else transcript
            self.last_heard_text = " ".join(heard.split())
            self.last_heard_time = self.robot.getTime()
            if timing:
                self.with_voice_turn(timing, self.dispatch_spoken_text, transcript)
            else:
                self.dispatch_spoken_text(transcript)

        while True:
            try:
                status, epoch, transcript, result = self.dialogue_results.get_nowait()
            except Empty:
                break
            if epoch != self.dialogue_epoch:
                self.log("local_dialogue", "stale_result_discarded")
                continue
            if getattr(self, "dialogue_pending_epoch", None) == epoch:
                self.dialogue_pending_epoch = None
            if status == "classroom":
                pending = getattr(self, "voice_pending", None)
                if pending and pending[0] == epoch:
                    self.voice_pending = None
                    self.with_voice_turn(pending[1], self.room.receive, transcript, result)
                else:
                    self.room.receive(transcript, result)
                continue
            if status == "ok":
                self.dialogue_history.extend((
                    ("user", transcript), ("assistant", result.response)
                ))
                self.dialogue_history = self.dialogue_history[-8:]
                if result.action == "move_to_object":
                    self.handle_natural_object_request(transcript, result)
                else:
                    self.set_emotion(result.emotion, spoken=True)
                    self.say(result.response)
                self.log("local_dialogue", "spoken", schema_valid=True, action=result.action,
                         response_char_count=len(result.response), emotion=result.emotion)
            else:
                self.set_emotion("neutral")
                self.say("My local conversation model is unavailable right now.")
                self.log("local_dialogue", "error", reason="backend_or_schema_error")

    def cancel_pending_dialogue(self):
        """Invalidate in-flight answers and discard requests that have not started."""
        self.dialogue_epoch = getattr(self, "dialogue_epoch", 0) + 1
        active = getattr(self, "active_inference", None)
        if active is not None:
            active.cancel()
        self.dialogue_pending_epoch = None
        self.voice_pending = None
        requests = getattr(self, "dialogue_requests", None)
        if requests is None:
            return
        while True:
            try:
                requests.get_nowait()
            except Empty:
                break

    def log(self, command, outcome, **extra):
        trial = getattr(self, "trial_recorder", None)
        active_trial_id = trial.current.trial_id if trial and trial.current else None
        row = {
            "monotonic_s": time.perf_counter(),
            "session_id": self.session_id,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "simulated_time_s": round(self.robot.getTime(), 3),
            "command": command,
            "mode": self.mode,
            "outcome": outcome,
            **({"trial_id": active_trial_id} if active_trial_id else {}),
            **extra,
        }
        if self.evaluation:
            self.evaluation.observe(row)
        with self.event_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(format_status_event(row), flush=True)

    def set_camera_view(self, view=None):
        """Cycle the portrait, room, overhead and follow cameras."""
        views = ("portrait", "side", "overview", "overhead", "robot")
        if self.aktobe and view is None and self.camera_view == "welcome":
            view = "side"
        if view is None:
            view = views[(views.index(self.camera_view) + 1) % len(views)]
        if view not in views and not (self.aktobe and view == "welcome"):
            raise ValueError(f"unknown camera view: {view}")
        self.camera_view = view
        self.viewpoint_fov.setSFFloat(0.9 if view == "portrait" else self.room_fov)
        if self.aktobe and view in AKTOBE_VIEWS:
            position, target, up, fov = AKTOBE_VIEWS[view]
            self.viewpoint_fov.setSFFloat(fov)
            self._apply_viewpoint(position, target, up)
        elif view == "side":
            # Side-on to the X-axis route: robot, operator, floor markers, and
            # the separate tabletop setup remain visible in one composition.
            position, target, up = (2.8, -5.2, 3.0), (-0.35, -0.1, 0.55), (0.0, 0.0, 1.0)
            self._apply_viewpoint(position, target, up)
        elif view == "overview":
            position, target, up = (2.9, -4.3, 4.1), (0.0, 0.0, 0.55), (0.0, 0.0, 1.0)
            self._apply_viewpoint(position, target, up)
        elif view == "overhead":
            position, target, up = (0.0, -0.1, 7.0), (0.0, -0.1, 0.0), (0.0, -1.0, 0.0)
            self._apply_viewpoint(position, target, up)
        else:
            self.update_robot_follow_view()
        self.log("viewpoint", "changed", view=view)

    def _apply_viewpoint(self, position, target, up=(0.0, 0.0, 1.0)):
        self.viewpoint_position.setSFVec3f(list(position))
        self.viewpoint_orientation.setSFRotation(
            list(look_at_orientation(position, target, up))
        )

    def update_robot_follow_view(self):
        if self.camera_view not in {"robot", "portrait"}:
            return
        x, y, z = self.gps.getValues()
        yaw = self.imu.getRollPitchYaw()[2]
        if not all(math.isfinite(value) for value in (x, y, z, yaw)):
            return
        if self.aktobe:
            self._apply_viewpoint(*classroom_follow((x, y, z), yaw, self.camera_view == "portrait"))
            return
        if self.camera_view == "portrait":
            self._apply_viewpoint(*portrait_view((x, y, z), yaw))
            return
        local_x, local_y = 1.05, -1.35
        offset_x = math.cos(yaw) * local_x - math.sin(yaw) * local_y
        offset_y = math.sin(yaw) * local_x + math.cos(yaw) * local_y
        position = (x + offset_x, y + offset_y, z + 1.05)
        target = (x, y, z + 0.30)
        self._apply_viewpoint(position, target)

    def finish_interaction(self, reason):
        recorder = getattr(self, "interaction", None)
        if recorder is not None and recorder.active is not None:
            summary = recorder.finish(self.robot.getTime(), time.perf_counter(), reason)
            self.log("interaction", "completed", **summary)

    def _start_interaction(self, kind, now):
        self.finish_interaction("superseded")
        record = self.interaction.start(
            kind, now, time.perf_counter(), joints=getattr(self, "measured_joints", None),
            face_signature=getattr(self, "display_signature", ""),
        )
        if record is not None:
            self.log("interaction", "started", interaction_id=record["id"], kind=kind)

    def _interaction_dispatch(self, channel, kind="response", **extra):
        """Record one output channel command inside a common interaction."""
        recorder = getattr(self, "interaction", None)
        if recorder is None:
            return None
        now = self.robot.getTime()
        if recorder.active is None or channel in recorder.active["dispatch"]:
            self._start_interaction(kind, now)
        record = recorder.dispatch(channel, now, time.perf_counter(),
                                   joints=getattr(self, "measured_joints", None), **extra)
        if record is not None:
            self.log("interaction_channel", "dispatched",
                     interaction_id=record["id"], channel=channel)
        return record

    def _observe_interaction(self, method, *args):
        recorder = getattr(self, "interaction", None)
        if recorder is None:
            return None
        event = getattr(recorder, method)(*args, time.perf_counter())
        if isinstance(event, list):
            for item in event:
                self.log("interaction_channel", "onset", **item)
            return event
        if event is not None:
            self.log("interaction_channel", "onset", **event)
        return event

    def recover(self, reason, message):
        """A bounded recovery cue: expressive face and arms, short speech, then neutral."""
        cue = {
            "sensor_fault": ("surprised", "shake"),
            "blocked": ("thinking", "shake"),
            "timeout": ("sad", None),
            "unreadable": ("thinking", None),
            "uncertain": ("thinking", None),
            "unclear": ("thinking", None),
            "busy": ("thinking", None),
            "vision": ("thinking", None),
            "screen": ("thinking", None),
        }.get(reason, ("thinking", None))
        emotion, gesture = cue
        now = self.robot.getTime()
        if getattr(self, "interaction", None) is not None:
            self._start_interaction("recovery", now)
        if gesture and self.action in (None, "wave") and not self.emergency_stop:
            self.head_motion.signal(gesture, now)
            self._interaction_dispatch("gaze", kind="recovery")
        self.set_emotion(emotion)
        self.say(message, utterance_type="recovery")
        self.recovery_emotion = emotion
        self.recovery_until = now + 2.0
        self.log("recovery", "cue", reason=reason, emotion=emotion, gesture=gesture or "none")

    def say(self, message, utterance_type="response", *, referent_bearing=None):
        self.speech_bearing = referent_bearing if utterance_type == "response" else None
        classroom = getattr(self, "aktobe", False)
        speech = phrase(message, getattr(self, "emotion", "neutral"), expressive=(
            classroom and utterance_type != "safety" and getattr(self, "use_prosody", True)))
        if classroom:
            message = speech.text
        self.speech_cues = speech_cues(message, rates=speech.rates)
        if getattr(self, "aktobe", False):
            self.speech_accents = accent_cues(self.speech_cues) if utterance_type != "safety" else ()
        self.playback_start = None
        self.last_utterance = message
        now = self.robot.getTime()
        self.last_robot_speech_time = now
        self.last_speaker_playback_state = None
        self.robot_speech_guard_duration_s = estimate_robot_speech_duration_s(message)
        if speech.rates:
            scale = sum(1. / rate for rate in speech.rates) / len(speech.rates)
            self.robot_speech_guard_duration_s = min(30., self.robot_speech_guard_duration_s * scale)
        self.robot_speech_suppression_duration_s = self.robot_speech_guard_duration_s + 0.3
        if utterance_type == "safety":
            self.speaker.stop()
        recorder = getattr(self, "interaction", None)
        if recorder is not None:
            if (recorder.active is None or recorder.active["finished"]
                    or "speech" in recorder.active["dispatch"]):
                self._start_interaction(utterance_type, now)
            if "face" not in recorder.active["dispatch"]:
                self._interaction_dispatch("face", kind=utterance_type,
                                           signature=getattr(self, "display_signature", ""))
            if "arm" not in recorder.active["dispatch"]:
                self._interaction_dispatch("arm", kind=utterance_type)
            if ("gaze" not in recorder.active["dispatch"] and utterance_type != "safety"
                    and not getattr(self, "emergency_stop", False)
                    and getattr(self, "action", None) not in ("approach", "search_target")):
                head = getattr(self, "head_motion", None)
                if (head is not None and getattr(head, "gesture", None) is None
                        and not (head.aim and now < head.aim[1])
                        and not getattr(getattr(self, "room", None), "nod_until", 0)):
                    if self.speech_bearing is None:
                        head.glance(now)
                    self._interaction_dispatch("gaze", kind=utterance_type)
        record = self._interaction_dispatch("speech", kind=utterance_type)
        self.last_robot_speech_wall = time.monotonic()
        timing = getattr(self, "voice_turn", None)
        self.voice_playback = (timing, self.last_robot_speech_wall) if timing else None
        self.voice_turn = None
        try:
            self.speaker.speak(speech.markup if classroom else message, 1.0)
        except (RuntimeError, ValueError):
            if not classroom or speech.markup == speech.text:
                raise
            self.use_prosody = False
            self.log("voice_output", "plain_text_fallback")
            self.speaker.speak(speech.text, 1.0)
        extra = {"interaction_id": record["id"]} if record is not None else {}
        self.log(
            "voice_output", "started", response_char_count=len(message),
            utterance_type=utterance_type, **extra,
        )

    def speech_aperture(self, now):
        start = getattr(self, "playback_start", None)
        if not self.last_speaker_playback_state or start is None:
            return 0.0
        return aperture_at(self.speech_cues, now - start)

    def draw_face(self, emotion, time_s=None):
        self.spoken_face_pending = False
        self.emotion = emotion
        if time_s is None:
            time_s = self.robot.getTime()
        # A deliberate glance leads the neck. Navigation follows fresh camera pixels.
        pixel = self.latest_recognition.get(self.active_target_id)
        gaze, elevation = self.head_motion.eye_lead(time_s)
        if (pixel and self.action == "approach" and self.last_recognition_time is not None
                and not (getattr(self, "aktobe", False) and abs(gaze) > .2)
                and time_s - self.last_recognition_time <= MAX_RECOGNITION_AGE):
            # Camera right is the viewer's left on the outward-facing panel.
            gaze = 1 - 2 * pixel[0] / self.camera.getWidth()
            elevation = 2 * pixel[1] / self.camera.getHeight() - 1
        speaking = bool(self.last_speaker_playback_state)
        draw_visor(self.face, emotion, time_s,
                   speaking=speaking, gaze=gaze, elevation=elevation,
                   attention=getattr(self.head_motion, "attention", 0.),
                   aperture=self.speech_aperture(time_s))
        signature = (
            f"{emotion}|{gaze:.2f}|{elevation:.2f}|{int(speaking)}"
        )
        self.display_signature = signature
        self.last_face_frame_time = time_s
        self._observe_interaction("observe_face", signature, time_s)

    def update_face_animation(self):
        light = status_light(locked=self.emergency_stop, action=self.action,
                             pending=self.dialogue_pending_epoch is not None,
                             speaking=bool(self.last_speaker_playback_state))
        if light != self.last_light:
            self.chest_light.set(int(light))
            self.last_light = light
        now = self.robot.getTime()
        if not self.spoken_face_pending and now - self.last_face_frame_time >= 0.06:
            self.draw_face(self.emotion, now)

    def capture_scene(self, name):
        """Export the rendered 3D viewport for visual QA and scripted demos."""
        if self.capture_dir:
            path = self.capture_dir / f"{name}.png"
            self.robot.exportImage(str(path), 95)
            camera_path = self.capture_dir / f"{name}_robot_camera.png"
            camera_ok = self.camera.saveImage(str(camera_path), 95)
            self.log(
                "scene_capture", "exported", file=str(path),
                robot_camera_file=str(camera_path) if camera_ok == 0 else None,
            )

    def tracks(self, left, right):
        if self.mode != "floor" or self.emergency_stop:
            left = right = 0.0
        for motor in self.left_tracks:
            motor.setVelocity(left)
        for motor in self.right_tracks:
            motor.setVelocity(right)

    def stop(self, reason="command", *, announce=True):
        if getattr(self, "voice_listener", None):
            self.voice_listener.interrupt()
        if self.aktobe:
            self.room.reset()
            self.room.saved = None
        self.clarify_until = None
        self.cancel_pending_dialogue()
        if hasattr(self, "head_motion"):
            self.head_motion.aim = self.head_motion.gesture = None
        self.last_stop_had_motion = self.approach_motion_started
        self.last_stop_reason = reason
        self.tracks(0.0, 0.0)
        self.action = None
        self.target = None
        self.active_target_id = None
        self.pending_scene_target_search = None
        self.pending_stop_time = (
            self.command_received_at
            if self.command_received_at is not None else self.robot.getTime()
        )
        self.pending_movement_response_start = None
        self.pending_greeting_response_start = None
        self.approach_motion_started = False
        self.stop_detector.stable_count = 0
        self.recovery_until = None
        self.recovery_emotion = None
        self.log("stop", "commanded", reason=reason)
        self._interaction_dispatch(
            "face", kind="stop", signature=getattr(self, "display_signature", "")
        )
        self._interaction_dispatch("arm", kind="stop")
        self.draw_face("surprised")
        if self.aktobe and not self.emergency_stop:
            # A brief stop acknowledgement must not leave the waiting face startled.
            self.expressive_until = self.robot.getTime() + 1.25
        self.log("face_display", "emotion_started", emotion="surprised")
        if announce:
            self.say("Stopped.", utterance_type="safety")

    def update_stop_measurement(self):
        now = self.robot.getTime()
        sample = self.stop_detector.update(
            tuple(sensor.getValue() for sensor in self.track_sensors), now
        )
        self.current_wheel_speed = max(abs(speed) for speed in sample.wheel_speeds)
        self._observe_interaction("observe_motion", self.current_wheel_speed, now)
        if self.pending_stop_time is not None and sample.stopped:
            self.log(
                "stop",
                "confirmed",
                stopping_time_s=round(now - self.pending_stop_time, 3),
                max_wheel_speed_rad_s=round(max(abs(speed) for speed in sample.wheel_speeds), 4),
                reason=self.last_stop_reason,
            )
            self.pending_stop_time = None
            trial = self.trial_recorder.current
            if (
                trial and trial.scenario == "stop"
                and self.last_stop_reason == "command" and self.last_stop_had_motion
            ):
                self.trial_scenario_success = True

    def set_emotion(self, emotion, *, spoken=False):
        if getattr(self, "aktobe", False):
            self.expressive_until = None if emotion == "neutral" else self.robot.getTime() + 3.2
        record = self._interaction_dispatch(
            "face", signature=getattr(self, "display_signature", "")
        )
        interaction_id = record["id"] if record is not None else None
        self._interaction_dispatch("arm")
        if spoken:
            # The arm motors and speaker also take effect at robot.step().
            # Keep the thinking face until the same output cycle. Immediate
            # safety cues always replace any pending expression.
            self.emotion = emotion
            self.spoken_face_pending = True
        else:
            self.draw_face(emotion)
        extra = {"interaction_id": interaction_id} if interaction_id is not None else {}
        self.log("face_display", "emotion_started", emotion=emotion, **extra)
        self.log("arm_pose", "emotion_started", emotion=emotion, **extra)

    def update_body_motion(self):
        now = self.robot.getTime()
        measured = tuple(sensor.getValue() for sensor in self.pose_sensors)
        if all(map(math.isfinite, measured)):
            self.measured_joints = measured
            self._observe_interaction("observe_joints", measured, now)
        if getattr(self, "recovery_until", None) is not None and now >= self.recovery_until:
            self.recovery_until = None
            if (not self.emergency_stop and self.recovery_emotion == self.emotion
                    and not self.action and not getattr(self, "dialogue_pending_epoch", None)):
                self.recovery_emotion = None
                self.set_emotion("neutral")
                self.log("recovery", "neutral")
        navigating = self.action in {"approach", "search_target"}
        bearing = None
        room = getattr(self, "room", None) if getattr(self, "aktobe", False) else None
        if room and getattr(self, "expressive_until", None) is not None:
            if (self.action or self.emergency_stop or self.last_speaker_playback_state
                    or self.dialogue_pending_epoch is not None or room.current
                    or (room.proposed and now <= room.expires)):
                self.expressive_until = max(self.expressive_until, now + .85)
            elif now >= self.expressive_until:
                self.set_emotion("neutral")
        if navigating and room and room.drive.key:
            bearing = room.drive.look_bearing(tuple(self.gps.getValues()[:2]), self.imu.getRollPitchYaw()[2])
        elif (self.action == "approach" and self.target is not None
                and self.active_target_id in self.latest_recognition
                and self.last_recognition_time is not None
                and now - self.last_recognition_time <= MAX_RECOGNITION_AGE):
            x, y, _ = self.gps.getValues()
            direction = math.atan2(self.target[1] - y, self.target[0] - x)
            delta = direction - self.imu.getRollPitchYaw()[2]
            bearing = math.atan2(math.sin(delta), math.cos(delta))

        # Latch measured joint positions once so a stop cannot finish a queued wave.
        if self.emergency_stop and not self.pose_locked:
            actual = tuple(sensor.getValue() for sensor in self.pose_sensors)
            if all(map(math.isfinite, actual)):
                self.head_motion.angles = actual[:2]
                self.gestures.angles = actual[2:4]
                self.gestures.wrists = actual[4:]
                self.pose_locked = True
        elif not self.emergency_stop:
            self.pose_locked = False
        state = dict(speaking=bool(self.last_speaker_playback_state),
                     waving=self.action == "wave", locked=self.emergency_stop)
        emphasis = self.speech_aperture(now)
        accent = 0.
        presentation = None
        if room and state["speaking"] and getattr(self, "playback_start", None) is not None:
            accent = accent_at(getattr(self, "speech_accents", ()), now - self.playback_start)
            emphasis = abs(accent)
            if not self.action and not state["locked"] and self.dialogue_pending_epoch is None:
                presentation = Presentation.at(getattr(self, "speech_bearing", None),
                                               now - self.playback_start)
        gate = getattr(getattr(self, "voice_listener", None), "voice_gate", None)
        listening = bool(room and getattr(self, "voice_input_active", False) and gate and gate.active)
        head = self.head_motion.sample(now, self.emotion, emphasis=emphasis, navigating=navigating,
                                       listening=listening, presentation=presentation,
                                       bearing=bearing, thinking=self.dialogue_pending_epoch is not None,
                                       **state)
        arms = self.gestures.sample(now, self.emotion, emphasis=emphasis,
                                    navigating=navigating, accent=accent, presentation=presentation, **state)
        self.commanded_joints = head + arms + self.gestures.wrists
        for motor, angle in zip(self.pose_motors, self.commanded_joints):
            motor.setPosition(angle)

    def begin_approach(self, target, label, response=None, emotion="thinking", target_id=None):
        if self.mode != "floor":
            self.say("Movement is disabled in tabletop mode.")
            self.log(label, "rejected_tabletop")
            return
        if self.emergency_stop:
            self.say("Emergency stop is active.")
            self.log(label, "rejected_emergency_stop")
            return
        self.target = target
        self.active_target_id = target_id or (
            "operator" if label == "come_to_me"
            else "marker" if label == "go_to_marker"
            else None
        )
        self.action = "approach"
        if self.aktobe and self.camera_view in {"side", "welcome"}:
            # The front camera looks away from the screen and desk.
            self.set_camera_view("robot")
        self.approach_started_at = self.robot.getTime()
        self.approach_motion_started = False
        self.pending_movement_response_start = (
            self.command_received_at
            if self.command_received_at is not None else self.robot.getTime()
        )
        self.log(label, "accepted", target=target, target_id=self.active_target_id)
        self.set_emotion(emotion)
        self._interaction_dispatch("movement", kind="movement")
        if response is None:
            response = "Coming to you." if label == "come_to_me" else "Moving to the marked target."
        self.say(response)

    def handle_natural_object_request(self, transcript, result):
        """Validate a model-proposed target against speech, visibility and safety gates."""
        now = self.robot.getTime()
        recognition_age = (
            None if self.last_recognition_time is None
            else now - self.last_recognition_time
        )
        rejection = validate_scene_navigation(
            transcript,
            result.target_id,
            self.mode,
            self.emergency_stop,
            self.latest_recognition,
            recognition_age,
        )
        node = self.scene_target_nodes.get(result.target_id)
        if rejection == "unknown_target":
            self.say("I cannot identify that object in this scene. Please name a visible object.")
            self.log("object_request", rejection, target_id=result.target_id)
            return
        if node is None:
            self.say("That scene object is unavailable in this simulation.")
            self.log("object_request", "rejected_missing_scene_node", target_id=result.target_id)
            return
        if rejection in {"intent_not_explicit", "intent_target_mismatch"}:
            self.say("Which object do you mean? Please name a visible target.")
            self.log("object_request", rejection, target_id=result.target_id)
            return
        if rejection in {"rejected_tabletop", "rejected_emergency_stop"}:
            self.say("I can only drive to an object in floor mode, with the emergency stop cleared.")
            self.log("object_request", rejection, target_id=result.target_id)
            return
        if rejection in {"recognition_frame_stale", "target_not_visible"}:
            self.start_scene_target_search(transcript, result)
            return
        position = node.getPosition()
        target = (float(position[0]), float(position[1]))
        self.command_received_at = now
        try:
            self.begin_approach(
                target, "natural_language_navigation", response=result.response,
                emotion=result.emotion, target_id=result.target_id,
            )
        finally:
            self.command_received_at = None

    def start_scene_target_search(self, transcript, result):
        """Turn in place briefly when a named, registered target is out of view."""
        if self.mode != "floor" or self.emergency_stop:
            self.say("I can only look for an object in floor mode with the emergency stop cleared.")
            self.log("object_search", "rejected_safety_state", target_id=result.target_id)
            return
        started_at = self.robot.getTime()
        self.pending_scene_target_search = {
            "transcript": transcript,
            "result": result,
            "started_at": started_at,
            "command_received_at": (
                self.command_received_at
                if self.command_received_at is not None else started_at
            ),
        }
        self.action = "search_target"
        self.target = None
        self.approach_motion_started = False
        self.set_emotion("thinking")
        self.say(f"I cannot see the {SCENE_TARGETS[result.target_id]['spoken_name']} yet. I will look around.")
        self.log(
            "object_search", "started", target_id=result.target_id,
            timeout_s=TARGET_SEARCH_TIMEOUT_S,
        )

    def update_scene_target_search(self):
        """Rotate safely until a fresh camera frame sees the named target or times out."""
        pending = self.pending_scene_target_search
        if pending is None:
            self.tracks(0.0, 0.0)
            self.action = None
            return
        now = self.robot.getTime()
        target_id = pending["result"].target_id
        state = target_search_state(
            target_id and SCENE_TARGETS[target_id]["model"] in self.latest_recognition,
            self.last_recognition_time is not None
            and now - self.last_recognition_time <= MAX_RECOGNITION_AGE,
            self.mode,
            self.emergency_stop,
            now - pending["started_at"],
        )
        if state in {"rejected_tabletop", "rejected_emergency_stop"}:
            self.tracks(0.0, 0.0)
            self.pending_scene_target_search = None
            self.action = None
            self.log("object_search", "cancelled", target_id=target_id, reason=state)
            return
        if state == "found":
            self.tracks(0.0, 0.0)
            self.pending_scene_target_search = None
            self.action = None
            self.log("object_search", "target_found", target_id=target_id)
            self.command_received_at = pending["command_received_at"]
            try:
                self.handle_natural_object_request(pending["transcript"], pending["result"])
            finally:
                self.command_received_at = None
            return
        if state == "not_found":
            self.tracks(0.0, 0.0)
            self.pending_scene_target_search = None
            self.action = None
            label = SCENE_TARGETS[target_id]["spoken_name"]
            self.set_emotion("sad")
            self.say(f"I could not find the {label}. Please turn me toward it and ask again.")
            self.log("object_search", "timed_out", target_id=target_id, elapsed_s=round(now - pending["started_at"], 2))
            return
        self.tracks(-TURN_SPEED, TURN_SPEED)

    def refresh_recognition(self):
        """Pair each inspection image with the recognition boxes from that step."""
        now = self.robot.getTime()
        if 0 <= now - self.last_recognition_refresh < self.recognition_period / 1000 - 1e-6:
            return
        self.last_recognition_refresh = now
        self.latest_recognition = {}
        self.recognition_boxes = {}
        self.recognition_frame = None
        ambiguous = set()
        for item in self.camera.getRecognitionObjects():
            label = item.getModel()
            if label:
                x, y = item.getPositionOnImage()
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                if label in self.latest_recognition:
                    ambiguous.add(label)
                self.latest_recognition[label] = (float(x), float(y))
                if self.aktobe and label.startswith("scene-"):
                    w, h = item.getSizeOnImage()
                    self.recognition_boxes[label] = (x, y, w, h)
        for label in ambiguous:
            self.recognition_boxes.pop(label, None)
        if (self.aktobe and self.room.current in {"inspect", "inspect_slide", "observe"}
                and not self.room.waiting_image):
            image = self.camera.getImage()
            if image:
                self.recognition_frame = (self.camera.getWidth(), self.camera.getHeight(), bytes(image))
        self.last_recognition_time = now
        recognised_models = sorted(self.latest_recognition)
        if recognised_models != self.last_recognised_models:
            self.last_recognised_models = recognised_models
            self.log("camera_recognition", "scene_objects_updated", models=recognised_models)

    def detected_operator_target(self):
        """Use camera visibility as a gate before reading the simulated pose."""
        if self.operator_node is None:
            self.say("There is no simulated operator in this room.")
            return None
        now = self.robot.getTime()
        if (
            self.last_recognition_time is None
            or now - self.last_recognition_time > MAX_RECOGNITION_AGE
        ):
            self.log("come_to_me", "rejected_vision", reason="recognition_frame_stale")
            self.say("I need a fresh camera image. Please repeat the command.")
            return None
        target = recognized_world_target(
            self.latest_recognition,
            "operator-torso",
            self.operator_node.getPosition(),
        )
        if target is None:
            self.log("come_to_me", "rejected_vision", reason="operator_not_visible")
            self.say("I cannot see you. Please move into view and repeat the command.")
            return None
        image_x, image_y = self.latest_recognition["operator-torso"]
        self.log(
            "come_to_me", "vision_target_selected", target="operator",
            image_x=round(image_x, 1), image_y=round(image_y, 1),
        )
        return target

    def pointed_marker_target(self):
        self.last_selected_marker = None
        if self.robot.getTime() < self.pointing_pose_ready_time:
            self.log("go_to_marker", "rejected_vision", reason="waiting_for_next_camera_frame")
            self.say("Please hold your pointing pose while I check the camera.")
            return None
        shoulder = self.latest_recognition.get("operator-shoulder")
        fingertip = self.latest_recognition.get("operator-fingertip")
        markers = [
            ImagePoint(label, *self.latest_recognition[label])
            for label in self.marker_nodes
            if label in self.latest_recognition
        ]
        result = select_pointed_target(shoulder, fingertip, markers)
        if result.target is None:
            self.log("go_to_marker", "rejected_vision", reason=result.reason)
            trial = self.trial_recorder.current
            if trial and trial.scenario == "approach_marked_target":
                self.log(
                    "target_selection", "rejected", expected=trial.target,
                    reason=result.reason,
                )
            self.say("I cannot identify the pointed marker. Please point again.")
            return None
        self.last_selected_marker = result.target
        marker_position = self.marker_nodes[result.target].getPosition()
        target_xy = (float(marker_position[0]), float(marker_position[1]))
        self.log(
            "go_to_marker", "vision_target_selected", target=result.target,
            pointing_error_deg=round(result.angular_error_deg or 0.0, 2),
        )
        return target_xy

    def set_simulated_pointing_target(self, target_label):
        """Reposition the virtual fingertip to create a repeatable pointing pose."""
        marker = self.marker_nodes[target_label].getPosition()
        shoulder = self.pointing_nodes["operator-shoulder"].getPosition()
        dx, dy = marker[0] - shoulder[0], marker[1] - shoulder[1]
        # The visible pole extends above its floor marker; aim at its centre.
        dz = marker[2] + 0.28 - shoulder[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length <= 0.0:
            return
        extension = 0.55
        fingertip = self.pointing_nodes["operator-fingertip"]
        fingertip.getField("translation").setSFVec3f([
            shoulder[0] + dx / length * extension,
            shoulder[1] + dy / length * extension,
            shoulder[2] + dz / length * extension,
        ])
        self.pointing_pose_ready_time = self.robot.getTime() + 1.0
        self.log("simulated_pointing_pose", "set", target=target_label)

    def update_approach(self):
        if self.robot.getTime() - self.approach_started_at >= 60.0:
            self.log("approach", "timed_out", target_id=self.active_target_id)
            self.stop("approach_timeout")
            return
        range_m = float("nan") if self.range_fault_injected else float(self.range_sensor.getValue())
        range_decision = self.range_safety.evaluate(
            range_m, max_range_m=1.5, stop_distance_m=0.50
        )
        if range_decision.status == "retry":
            self.tracks(0.0, 0.0)
            if not self.range_retry_announced:
                self.say("The front sensor gave an invalid reading. Checking once more.")
                self.log("range_sensor", "retry", reason="invalid_reading")
                self.range_retry_announced = True
            return
        if range_decision.status == "sensor_fault":
            self.log("range_sensor", "stopped", reason="two_invalid_readings")
            self.range_retry_announced = False
            self.stop("range_sensor_failed")
            return
        if range_decision.status == "obstacle":
            x, y, _ = self.gps.getValues()
            centre_distance = math.hypot(self.target[0] - x, self.target[1] - y)
            yaw = self.imu.getRollPitchYaw()[2]
            target_yaw = math.atan2(self.target[1] - y, self.target[0] - x)
            heading_error = abs(math.atan2(math.sin(target_yaw-yaw), math.cos(target_yaw-yaw)))
            self.range_retry_announced = False
            if centre_distance <= 1.0 and heading_error < 0.20:
                self.complete_approach(range_decision.distance_m, "front_sensor_to_surface")
            else:
                self.log("range_sensor", "stopped", reason="unexpected_front_return", distance_m=round(range_decision.distance_m, 3))
                self.stop("unexpected_front_return")
            return
        if self.range_retry_announced:
            self.log("range_sensor", "retry_recovered")
            self.range_retry_announced = False

        x, y, _ = self.gps.getValues()
        yaw = self.imu.getRollPitchYaw()[2]
        stop_distance = approach_standoff_distance(
            self.active_target_id, (x, y), self.target,
        )
        command = approach_command(
            (x, y), yaw, self.target,
            stop_distance=max(APPROACH_DISTANCE, stop_distance),
            arrival_tolerance=ARRIVAL_TOLERANCE,
            max_speed=MAX_SPEED,
            turn_speed=TURN_SPEED,
        )
        if command.arrived:
            self.complete_approach(command.distance, "simulator_centre_distance")
            return
        self.tracks(command.left, command.right)
        if command.left or command.right:
            self.approach_motion_started = True
        if self.pending_movement_response_start is not None and (command.left or command.right):
            self.log(
                "movement", "started",
                response_time_s=round(self.robot.getTime() - self.pending_movement_response_start, 3),
            )
            self.pending_movement_response_start = None

    def complete_approach(self, distance, measurement):
        self.tracks(0.0, 0.0)
        self.action = None
        self.target = None
        self.active_target_id = None
        self.pending_movement_response_start = None
        self.approach_motion_started = False
        trial = self.trial_recorder.current
        if trial and trial.scenario == "approach_operator":
            self.trial_scenario_success = True
        elif trial and trial.scenario == "approach_marked_target":
            self.trial_scenario_success = self.trial_target_selection_correct is True
        self.set_emotion("happy")
        self.say("I have arrived.")
        self.log("approach", "arrived", distance=round(distance, 3), measurement=measurement)

    def update_wave(self):
        self.tracks(0.0, 0.0)
        self.wave_phase += TIME_STEP / 1000.0
        if self.pending_greeting_response_start is not None:
            self.log(
                "greeting", "gesture_started",
                response_time_s=round(self.robot.getTime() - self.pending_greeting_response_start, 3),
            )
            self.pending_greeting_response_start = None
        if self.wave_phase > 2.2:
            self.wave_phase = 0.0
            self.action = None
            trial = self.trial_recorder.current
            if trial and trial.scenario == "greeting":
                self.trial_scenario_success = True
            self.set_emotion("happy")
            self.log("greeting", "completed")

    def command(self, value):
        if self.aktobe and value in {"greet","wave_left","wave_right"} and self.room.drive.key:
            self.room.cancel(remember=True)
        if value == "operator":
            target = self.detected_operator_target()
            if target is not None:
                self.begin_approach(target, "come_to_me", target_id="operator")
        elif value == "marker":
            target = self.pointed_marker_target()
            if target is not None:
                trial = self.trial_recorder.current
                if trial and trial.scenario == "approach_marked_target":
                    correct = self.last_selected_marker == trial.target
                    self.trial_target_selection_correct = update_selection_success(
                        self.trial_target_selection_correct,
                        trial.target,
                        self.last_selected_marker,
                    )
                    self.log(
                        "target_selection", "correct" if correct else "incorrect",
                        expected=trial.target, selected=self.last_selected_marker,
                    )
                self.begin_approach(target, "go_to_marker", target_id=self.last_selected_marker)
        elif value == "stop":
            self.stop()
        elif value in {"greet", "wave_left", "wave_right"}:
            self.gestures.wave_side = "left" if value == "wave_left" else "right"
            self.gestures.wave_time = None
            self.head_motion.aim = self.head_motion.gesture = None
            self.tracks(0.0, 0.0)
            self.action = "wave"
            self.wave_phase = 0.0
            self.pending_greeting_response_start = (
                self.command_received_at
                if self.command_received_at is not None else self.robot.getTime()
            )
            self.log("greeting", "accepted")
            self._interaction_dispatch("gaze", kind="greeting")
            self.set_emotion("happy")
            self.say("Hello.")
        elif value in {"mode", "mode_floor", "mode_tabletop"}:
            if self.trial_recorder.current is not None:
                self.say("Finish the active trial before changing mode.")
                self.log("mode", "change_rejected_active_trial")
                return
            requested_mode = (
                "tabletop" if value == "mode" and self.mode == "floor"
                else "floor" if value == "mode"
                else "floor" if value == "mode_floor"
                else "tabletop"
            )
            if requested_mode == self.mode:
                self.say(f"I am already in {self.mode} mode.")
                self.log("mode", "unchanged", requested_mode=requested_mode)
                return
            self.stop("mode_change", announce=False)
            if requested_mode == "tabletop":
                self.translation_field.setSFVec3f(self.tabletop_start)
                self.mode = "tabletop"
            else:
                self.translation_field.setSFVec3f(self.floor_start)
                self.mode = "floor"
            self.rotation_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
            self.self_node.resetPhysics()
            if self.aktobe:
                self.set_camera_view("portrait" if self.mode == "tabletop" else "side")
            self.set_emotion("neutral")
            self.say(f"{self.mode} mode selected.")
            self.log("mode", "changed")
        elif value in {"emergency", "emergency_on", "emergency_off"}:
            self.emergency_stop = (
                not self.emergency_stop if value == "emergency"
                else value == "emergency_on"
            )
            self.stop("emergency_stop", announce=False)
            self.draw_face("angry" if self.emergency_stop else "neutral")
            self.say("Tracks locked." if self.emergency_stop else "Tracks unlocked. Waiting for a command.",
                     utterance_type="safety")
            self.log("emergency_stop", "active" if self.emergency_stop else "cleared")
        elif value == "range_fault":
            self.range_fault_injected = not self.range_fault_injected
            self.log("range_sensor_fault_injection", "enabled" if self.range_fault_injected else "disabled")
        else:
            self.set_emotion(value)

    def start_trial(self):
        if self.trial_recorder.current is not None:
            self.say("A trial is already active.")
            self.log("trial", "start_rejected_active_trial")
            return
        trial = self.trial_recorder.next_trial()
        if trial is None:
            self.say("All planned trials already have recorded outcomes.")
            self.log("trial", "plan_complete")
            return
        if trial.placement != self.mode:
            self.say(f"Trial {trial.trial_id} requires {trial.placement} mode.")
            self.log(
                "trial", "start_rejected_wrong_mode", trial_id=trial.trial_id,
                required_mode=trial.placement,
            )
            return
        if self.emergency_stop or self.range_fault_injected:
            self.say("Clear the emergency stop and sensor fault before a trial.")
            self.log("trial", "start_rejected_safety_state", trial_id=trial.trial_id)
            return

        self.tracks(0.0, 0.0)
        self.action = None
        self.target = None
        self.active_target_id = None
        self.approach_motion_started = False
        self.translation_field.setSFVec3f(FLOOR_START if self.mode == "floor" else TABLETOP_START)
        self.rotation_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
        self.self_node.resetPhysics()
        self.left_arm.setPosition(0.0)
        self.right_arm.setPosition(0.0)
        self.draw_face("neutral")
        self.stop_detector.stable_count = 0
        self.range_safety = RangeSafetyMonitor()
        self.pending_stop_time = None
        self.pending_movement_response_start = None
        self.pending_greeting_response_start = None
        self.trial_scenario_success = False
        self.trial_target_selection_correct = None
        trial = self.trial_recorder.start_next(self.robot.getTime())

        instruction = f"Run: {trial.command}."
        if trial.scenario == "stop":
            self.action = "approach"
            self.approach_started_at = self.robot.getTime()
            self.target = (1.45, -1.10)
            self.active_target_id = "operator"
            self.approach_motion_started = False
            self.set_emotion("thinking")
            instruction = "I am moving toward the operator. Say stop while the tracks are moving."
        if trial.scenario == "approach_marked_target":
            control_key = "3" if trial.target == "target-A" else "4"
            instruction = (
                f"Set the virtual pointing pose to {trial.target} with key {control_key}, "
                f"then say: {trial.command}."
            )
        self.say(f"Trial {trial.trial_id} started. {instruction}", utterance_type="trial_prompt")
        self.log(
            "trial", "started", trial_id=trial.trial_id, scenario=trial.scenario,
            placement=trial.placement,
        )

    def finish_trial(self, outcome):
        trial = self.trial_recorder.current
        if outcome == "pass" and trial and not self.trial_scenario_success:
            self.say("The required behaviour has not completed yet; record fail or continue the trial.")
            self.log("trial", "pass_rejected_incomplete", trial_id=trial.trial_id)
            return
        if outcome == "fail" and trial:
            # A failed attempt must not leave the simulated robot moving after
            # its result has been recorded. Do not call stop(): that path
            # represents the measured operator stop command in stop trials.
            self.tracks(0.0, 0.0)
            self.action = None
            self.target = None
            self.active_target_id = None
            self.approach_motion_started = False
            self.pending_movement_response_start = None
            self.pending_greeting_response_start = None
            self.pending_stop_time = None
            self.wave_phase = 0.0
            self.left_arm.setPosition(0.0)
            self.right_arm.setPosition(0.0)
            self.draw_face("neutral")
            self.log("trial", "failed_behaviour_cancelled", trial_id=trial.trial_id)
        try:
            row = self.trial_recorder.finish(outcome, self.robot.getTime())
        except RuntimeError:
            self.say("Start a trial before recording its result.")
            self.log("trial", "result_rejected_no_active_trial", requested_outcome=outcome)
            return
        self.say(
            f"Trial {row['trial_id']} recorded as {outcome}.",
            utterance_type="trial_result",
        )
        self.log(
            "trial", "result_recorded", trial_id=row["trial_id"], outcome=outcome,
            duration_s=float(row["duration_s"]),
        )

    def dispatch_spoken_text(self, text, *, keyboard=False, shortcut=False):
        """Handle Stop directly; route other speech through policy and local intent."""
        turn = text if isinstance(text, SpeechTurn) else None
        if turn:
            text = turn.text
        addressed_text = strip_conversation_wake_word(text)
        command_text = addressed_text if addressed_text is not None else text
        raw_decision = parse_spoken_command(text)
        decision = (
            raw_decision
            if raw_decision.action != "conversation"
            else parse_spoken_command(command_text)
        )
        now = self.robot.getTime()
        reported_speaking = self.speaker.isSpeaking()
        seconds_since_speech = (
            None if self.last_robot_speech_time is None
            else max(0.0, now - self.last_robot_speech_time)
        )
        speech_guard_active = (
            seconds_since_speech is not None
            and seconds_since_speech < getattr(
                self, "robot_speech_suppression_duration_s", 0.0
            )
        )
        # A withdrawal of permission must work while an approach is announced.
        # Only the cancellation path bypasses the normal echo guard.
        if getattr(self, "aktobe", False) and cancels_travel(command_text):
            self.stop("travel_cancelled")
            return
        # Decode can finish after playback. Apply the echo guard to when the
        # microphone heard the words, too, so old TTS cannot release a plan.
        timing = getattr(self, "voice_turn", None)
        last_wall = getattr(self, "last_robot_speech_wall", None)
        if timing and last_wall is not None:
            age_at_capture = timing.last_voiced_at - last_wall
            speech_guard_active = speech_guard_active or (
                0 <= age_at_capture < self.robot_speech_suppression_duration_s
            )
        suppress = not keyboard and not getattr(self, "evaluation", None) and should_suppress_during_robot_speech(
            text, speech_guard_active, seconds_since_speech,
            last_utterance=getattr(self, "last_utterance", None),
        )
        if (suppress and speech_guard_active and self.aktobe and not self.emergency_stop
                and addressed_interruption(
                    text, getattr(self, "last_utterance", ""),
                    active_destination=self.room.drive.key if decision.action == "conversation" else None,
                    task_active=decision.action == "conversation" and bool(
                        self.room.current or self.room.queue or self.room.proposed or self.room.waiting_image
                        or self.room.saved
                    ),
                )):
            self.speaker.stop()
            self.voice_playback = None
            self.last_speaker_playback_state = False
            self.release_speech_cues()
            # Do not hold the microphone closed for the rest of abandoned TTS.
            self.robot_speech_guard_duration_s = 0.0
            self.robot_speech_suppression_duration_s = seconds_since_speech + .3
            self.log("voice_output", "interrupted")
            suppress = False
        if suppress:
            self.log(
                "spoken_text", "ignored_during_robot_speech",
                speech_guard_active=speech_guard_active,
                reported_speaker_is_speaking=reported_speaking,
                seconds_since_robot_speech=(
                    None if seconds_since_speech is None
                    else round(seconds_since_speech, 3)
                ),
            )
            return
        if (self.aktobe and getattr(self, "dialogue_pending_epoch", None) is not None
                and not self.room.waiting_image):
            # A quick map answer must also supersede a previous model request.
            self.cancel_pending_dialogue()
        deadline = getattr(self, "clarify_until", None)
        self.clarify_until = None
        if deadline is not None and now <= deadline and decision.action == "conversation":
            target_id = named_destination(command_text, clarifying=True)
            if target_id:
                command_text = "approach the " + SCENE_TARGETS[target_id]["spoken_name"]
                self.log("object_request", "clarified", target_id=target_id)
        if not allow_action(decision, self.mode, self.emergency_stop):
            self.log("spoken_text", "rejected_by_safety_gate", action=decision.action)
            self.say("That action is unavailable in the current mode.")
            return
        if self.aktobe and decision.action not in {
            "stop", "mode_floor", "mode_tabletop", "emergency_on", "emergency_off",
            "status", "visible_objects", "approach_operator",
        }:
            if decision.action == "greet" and not command_text:
                command_text = "wave"
            self.room.handle(command_text, alternative=turn.alternative if turn else "",
                             semantic=bool(turn) or (keyboard and not shortcut))
            return
        if decision.action.startswith("look_") or decision.action in {"nod", "shake"}:
            if self.action in {"approach", "search_target"}:
                self.say("I need to keep watching my path.")
                return
            self.cancel_pending_dialogue()
            if decision.action in {"nod", "shake"}:
                self.head_motion.signal(decision.action, now)
                self.log("head", decision.action)
                return
            direction = decision.action.removeprefix("look_")
            self._start_interaction("look", now)
            self.head_motion.look(direction, now)
            self._interaction_dispatch("gaze")
            self.log("head", decision.action)
            self.say(f"Looking {direction}.")
            return
        if decision.action in {"status", "visible_objects"}:
            if not self.aktobe or not self.room.waiting_image:
                self.cancel_pending_dialogue()
            self.say(self.describe_scene(decision.action))
            self.log("scene_query", decision.action)
            return
        handlers = {
            "stop": lambda: self.command("stop"),
            "emergency_on": lambda: self.command("emergency_on"),
            "emergency_off": lambda: self.command("emergency_off"),
            "mode_floor": lambda: self.command("mode_floor"),
            "mode_tabletop": lambda: self.command("mode_tabletop"),
            "approach_operator": lambda: self.command("operator"),
            "greet": lambda: self.command("greet"),
            "wave_left": lambda: self.command("wave_left"),
            "wave_right": lambda: self.command("wave_right"),
            "emotion": lambda: self.command(decision.emotion),
        }
        handler = handlers.get(decision.action)
        if handler:
            self.cancel_pending_dialogue()
            self._cancel_scene_search_for_new_command()
            self.command_received_at = self.robot.getTime()
            try:
                handler()
                if decision.action == "emotion":
                    self.say(f"Here is my {decision.emotion} expression.")
            finally:
                self.command_received_at = None
            return
        navigation = scene_navigation_interaction(command_text)
        if navigation:
            self.cancel_pending_dialogue()
            self._cancel_scene_search_for_new_command()
            self.command_received_at = self.robot.getTime()
            try:
                if navigation.action == "move_to_object":
                    self.handle_natural_object_request(command_text, navigation)
                else:
                    if getattr(self, "action", None) == "approach":
                        self.stop("unclear_destination", announce=False)
                    if self.mode == "floor":
                        self.clarify_until = now + 15.0
                    self.set_emotion(navigation.emotion)
                    self.say(navigation.response)
                    self.log("object_request", "clarification_required")
            finally:
                self.command_received_at = None
            return
        if addressed_text == "":
            self.say("Yes?")
            self.log("spoken_text", "wake_word_acknowledged")
            return
        pending_epoch = getattr(self, "dialogue_pending_epoch", None)
        if pending_epoch == getattr(self, "dialogue_epoch", 0):
            self.log("local_dialogue", "busy_utterance_ignored")
            return
        self.log("spoken_text", "conversation_needed")
        self.set_emotion("thinking")
        try:
            epoch = self.dialogue_epoch
            # Query Webots only on its controller thread. The worker gets a text
            # snapshot assembled from registered objects, never a camera frame.
            scene_state = self.describe_scene("status") + " " + self.describe_scene("visible_objects")
            self.dialogue_requests.put_nowait((
                epoch, command_text, tuple(self.dialogue_history), scene_state,
            ))
            self.log("local_dialogue", "requested")
            self.dialogue_pending_epoch = epoch
        except Full:
            self.say("Please wait while I finish my last answer.")
            self.log("local_dialogue", "queue_full")

    def describe_scene(self, query):
        """Answer from the current sensors and controller, without guessing via an LLM."""
        if query == "visible_objects":
            if (getattr(self, "last_recognition_time", None) is None
                    or not 0 <= self.robot.getTime() - self.last_recognition_time <= MAX_RECOGNITION_AGE):
                return "I am waiting for a fresh camera frame."
            names = [item["spoken_name"] for item in SCENE_TARGETS.values()
                     if item["model"] in self.latest_recognition]
            if "scene-shelf" in self.latest_recognition:
                names.append("red bookshelf")
            if "operator" in self.latest_recognition:
                names.append("operator")
            if not names:
                return "I cannot see any registered objects right now."
            return "I can see the " + ", the ".join(names) + "."
        if self.emergency_stop:
            return "The tracks are locked for safety."
        if self.mode == "tabletop":
            return "I am on the tabletop. My tracks are locked."
        if self.action == "search_target":
            target = self.pending_scene_target_search["result"].target_id
            return "I am looking for the " + SCENE_TARGETS[target]["spoken_name"] + "."
        if self.action == "approach":
            if self.aktobe and self.room.drive.key:
                drive = self.room.drive
                key = drive.key
                if drive.clearance_deadline is not None:
                    return "I am waiting for the path to the " + place_name(key) + " to clear."
                place = drive.places.get(key)
                if not drive.map_valid or place is None:
                    return "I can't verify the destination right now."
                if drive.face_only:
                    return "I am turning towards the "+place_name(key)+"."
                distance = math.dist(self.gps.getValues()[:2], place.stand)
                return f"I am going to the {place_name(key)}, about {distance:.1f} metres away."
            target = SCENE_TARGETS.get(self.active_target_id, {})
            name = target.get("spoken_name", self.active_target_id)
            x, y, _ = self.gps.getValues()
            distance = math.dist((x, y), self.target)
            return f"I am approaching the {name}. Its centre is {distance:.1f} metres away."
        if self.action == "wave":
            return "I am waving."
        return "I am stationary in floor mode."

    def _cancel_scene_search_for_new_command(self):
        if getattr(self, "action", None) == "search_target":
            self.tracks(0.0, 0.0)
            self.pending_scene_target_search = None
            self.action = None
            self.log("object_search", "cancelled", reason="new_voice_command")

    def keyboard_command(self, key):
        if self.aktobe:
            if key == ord("J"):
                try:
                    if self.instruments.server:
                        self.instruments.close()
                    else:
                        self.instruments.open(self)
                except (OSError, RuntimeError, ValueError):
                    self.instruments.close()
                    self.log("instruments","unavailable")
                return
            if key == ord("K"):
                self.console.open()
                return
            if key == ord("G"):
                self.dispatch_spoken_text("wave", keyboard=True)
                return
            # The operator, marker trials and prerecorded showcase belong to the lab.
            if key in map(ord, "1234567BR"):
                return
            destinations = {ord("8"): "screen", ord("9"): "board", ord("0"): "desk"}
            if key in destinations:
                self.dispatch_spoken_text("go to the " + destinations[key], keyboard=True, shortcut=True)
                return
        mapping = {
            ord("1"): "operator", ord("2"): "marker", ord("S"): "stop", ord("G"): "greet",
            ord("T"): "mode", ord("E"): "emergency", ord("H"): "happy", ord("A"): "angry",
            ord("D"): "sad", ord("P"): "surprised", ord("Y"): "sleepy", ord("W"): "wink",
            ord("O"): "love", ord("I"): "thinking", ord("N"): "neutral",
            ord("F"): "range_fault",
        }
        command = mapping.get(key)
        if command:
            self.command_received_at = self.robot.getTime()
            try:
                self.command(command)
            finally:
                self.command_received_at = None
        elif key == ord("5"):
            self.start_trial()
        elif key == ord("6"):
            self.finish_trial("pass")
        elif key == ord("7"):
            self.finish_trial("fail")
        elif key == ord("3"):
            self.set_simulated_pointing_target("target-A")
        elif key == ord("4"):
            self.set_simulated_pointing_target("target-B")
        elif key == ord("R"):
            self.showcase.start(record=True)
        elif key == ord("B"):
            self.showcase.start()
        elif key == ord("V"):
            self.showcase.toggle_overlay()
        elif key == ord("C"):
            self.set_camera_view()

    def run(self):
        try:
            while self.robot.step(TIME_STEP) != -1:
                self.update_robot_follow_view()
                self.update_face_animation()
                self.refresh_recognition()
                self.update_stop_measurement()
                self.process_voice_io()
                if self.evaluation:
                    if not self.evaluation.step():
                        break
                    key = -1
                else:
                    self.showcase.update()
                    self.showcase.overlay()
                    key = self.keyboard.getKey()
                if key != -1 and key != self.last_keyboard_key:
                    self.keyboard_command(key)
                self.last_keyboard_key = key
                if self.aktobe:
                    self.console.update()
                    self.room.update()
                recorder = getattr(self, "interaction", None)
                if recorder is not None:
                    summary = recorder.tick(self.robot.getTime())
                    if summary is not None:
                        self.log("interaction", "completed", **summary)
                if self.action == "approach" and not self.aktobe:
                    self.update_approach()
                elif self.action == "wave":
                    self.update_wave()
                elif self.action == "search_target":
                    self.update_scene_target_search()
                self.update_body_motion()
                if self.aktobe and self.instruments.server:
                    try:
                        self.instruments.update(self)
                    except (ValueError, TypeError, RuntimeError, DialogueError):
                        self.instruments.close()
                        self.log("instruments","disabled")
        finally:
            if self.aktobe:
                self.instruments.close()
                self.console.close()
            if self.voice_listener:
                self.voice_listener.stop()
            self.cancel_pending_dialogue()
            try:
                self.dialogue_requests.put_nowait(None)
            except Full:
                pass


if __name__ == "__main__":
    TulparController().run()
