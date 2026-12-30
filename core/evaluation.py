"""Opt-in Webots evaluation using generated audio. Never starts the microphone."""

from collections import deque
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import subprocess
import time
from urllib.request import Request
from uuid import uuid4

from core.dialogue import generate_local_interaction, urlopen
from core.experiment import POSES, SEED, build_manifest, fingerprint, frames, synthesise
from core.microphone import MIN_WORD_CONFIDENCE, VoskMicrophone
from core.range_safety import RangeSafetyMonitor
from core.stop_measurement import WheelStopDetector
from core.voice_activity import FRAME_DURATION_MS, SAMPLE_RATE


PILOT = ("unknown", "ambiguous", "tabletop", "interlock", "expression-neutral-1",
         "expression-happy-2", "expression-sad-1", "stop-floor-a", "stop-floor-b",
         "approach-floor-a-target-A-1", "approach-floor-b-target-B-2")


def select_runs(profile):
    runs = build_manifest()
    if profile == "full":
        return runs
    if profile == "pilot":
        by_id = {run["run_id"]: run for run in runs}
        return [by_id[name + "-1"] for name in PILOT]
    selected = [run for run in runs if run["run_id"] == profile]
    if not selected:
        raise ValueError("Use pilot, full or an exact run ID from the manifest.")
    return selected


def prepare_dialogue(condition):
    """Ensure the requested Ollama model has been loaded or unloaded before timing."""
    if os.environ.get("TULPAR_LLM_BACKEND", "ollama").lower() != "ollama":
        raise ValueError("Warm/cold control requires Ollama.")
    model = os.environ.get("TULPAR_OLLAMA_MODEL", "qwen3:4b")
    endpoint = os.environ.get("TULPAR_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    if condition == "warm":
        # Use the actual chat schema and context size. Loading with default
        # /generate options can otherwise force a reload on the timed request.
        generate_local_interaction("Please introduce yourself in one short sentence.")
    else:
        payload = {"model": model, "stream": False, "keep_alive": 0}
        request = Request(endpoint + "/api/generate", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            if not json.load(response).get("done"):
                raise RuntimeError("Ollama did not complete model preparation.")
    with urlopen(Request(endpoint + "/api/ps"), timeout=10) as response:
        loaded = any(item["name"] == model for item in json.load(response)["models"])
    if loaded != (condition == "warm"):
        raise RuntimeError("Unconfirmed model state.")
    with urlopen(Request(endpoint + "/api/tags"), timeout=10) as response:
        return next(item["digest"] for item in json.load(response)["models"] if item["name"] == model)


def model_hash(path):
    digest = sha256()
    for file in sorted(Path(path).rglob("*")):
        if file.is_file():
            digest.update(file.relative_to(path).as_posix().encode())
            digest.update(sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def answer_coverage(case_id, answer):
    """Screen synthetic answers for topic terms, without retaining generated text.

    This independent diagnostic never influences the controller or trial outcome.
    It cannot establish correctness or replace listening to the spoken replies.
    """
    topics = {
        "dialogue-1": r"wav\w*|gestur\w*|approach\w*|driv\w*|mov\w*|speak\w*|express\w*",
        "dialogue-2": r"wheels?|tracks?|steer\w*|driv\w*|roll\w*",
        "dialogue-3": r"gestur\w*|wav\w*|joint\w*|claws?|shoulders?",
        "dialogue-4": r"see\w*|visib\w*|recogn\w*|observ\w*|detect\w*|identif\w*|view\w*",
    }
    if case_id not in topics:
        return "unscored"
    words = answer.lower().replace("’", "'")
    if re.search(r"\b(?:i (?:walk|fly)|i (?:can|will) (?:grip|carry|pick up|lift)|"
                 r"(?:don't|do not) have (?:a |any |physical |robot )*(?:arms|camera|wheels))\b", words):
        return "check_claim"
    return ("topic_match" if re.search(r"\b(?:" + topics[case_id] + r")\b", words)
            else "check_topic")


class SyntheticEvaluation:
    def __init__(self, controller, model_path, profile, root):
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        self.controller = controller
        self.runs = select_runs(profile)
        self.pending = deque(self.runs)
        self.run = None
        self.experiment_id = uuid4().hex
        self.folder = root / "logs" / self.experiment_id
        self.folder.mkdir(parents=True)
        controller.event_file = self.folder / "events.jsonl"
        self.model = Model(str(model_path))
        self.decoder = VoskMicrophone(model_path, self.receive, self.fail_audio,
                                       on_utterance_quality=self.quality)
        voice, self.clips = synthesise(run["prompt"] for run in self.runs)
        try:
            version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                              text=True, stderr=subprocess.DEVNULL).strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
        except (OSError, subprocess.CalledProcessError):
            version, dirty = None, None
        world = Path(controller.robot.getWorldPath())
        config = {
            "experiment_id": self.experiment_id, "profile": profile, "seed": SEED,
            "input": "synthetic_sapi_vad_vosk", "voice": voice, "rate": 0,
            "sample_rate": SAMPLE_RATE, "channels": 1, "sample_bits": 16,
            "frame_ms": FRAME_DURATION_MS, "min_confidence": MIN_WORD_CONFIDENCE,
            "voice_activity_mode": self.decoder.vad_aggressiveness, "max_clip_s": 10,
            "revision": version, "working_tree_modified": dirty, "world": world.name,
            "controller_sha256": sha256((root / "controllers/tulpar_controller/tulpar_controller.py").read_bytes()).hexdigest(),
            "world_sha256": sha256(world.read_bytes()).hexdigest(),
            "vosk_sha256": model_hash(model_path), "poses_xyz": POSES, "yaw": 0,
            "dialogue_model": os.environ.get("TULPAR_OLLAMA_MODEL", "qwen3:4b"),
            "manifest_sha256": fingerprint(self.runs), "runs": self.runs,
        }
        (self.folder / "manifest.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        self.events = []
        self.phase = "reset"
        self.failures = 0
        self.results = {}

    def observe(self, row):
        row["experiment_id"] = self.experiment_id
        row["input_path"] = "synthetic_sapi_vad_vosk"
        if self.run:
            if (self.run.get("kind") == "dialogue" and row.get("command") == "local_dialogue"
                    and row.get("outcome") == "spoken"):
                row["answer_coverage"] = answer_coverage(
                    self.run["case_id"], self.controller.last_utterance or "")
            row.update(run_id=self.run["run_id"], case_id=self.run["case_id"],
                       condition=self.run["condition"])
            self.events.append(row)

    def quality(self, confidence, accepted):
        self.controller.log("recognition", "quality", confidence=confidence, accepted=accepted)

    def fail_audio(self, error):
        raise RuntimeError("Synthetic audio failed")

    def receive(self, transcript):
        if self.dispatched:
            return
        self.dispatched = True
        self.controller.log("recognition", "dispatched")
        self.controller.dispatch_spoken_text(transcript)

    def reset(self, now):
        c = self.controller
        c.tracks(0, 0)
        c.speaker.stop()
        c.cancel_pending_dialogue()
        c.dialogue_history.clear()
        c.action = c.target = c.active_target_id = c.pending_scene_target_search = None
        c.pending_stop_time = c.pending_movement_response_start = None
        c.last_robot_speech_time = c.last_utterance = c.clarify_until = None
        c.last_speaker_playback_state = None
        c.stop_detector = WheelStopDetector()
        c.range_safety = RangeSafetyMonitor()
        c.approach_motion_started = False
        c.last_recognition_time = None
        c.latest_recognition.clear()
        c.last_recognition_refresh = now
        self.events = []
        self.run = self.pending.popleft()
        self.dispatched = False
        c.mode = "tabletop" if self.run["pose"] == "tabletop" else "floor"
        c.emergency_stop = self.run["emergency"]
        c.translation_field.setSFVec3f(list(POSES[self.run["pose"]]))
        c.rotation_field.setSFRotation([0, 0, 1, 0])
        c.self_node.resetPhysics()
        c.set_emotion("neutral")
        self.decoder.prepare_decoder(self.model)
        self.phase = "settle"
        self.ready_at = now + 1.2
        c.log("evaluation", "reset", pose=self.run["pose"], emergency=c.emergency_stop)

    def begin_input(self):
        c = self.controller
        clip = self.clips[self.run["prompt"]]
        self.audio = deque(frames(clip))
        self.duration = len(clip) / (SAMPLE_RATE * 2)
        self.phase = "audio"
        self.frame_index = 0
        self.events = []
        c.log("stimulus", "started", audio_sha256=sha256(clip).hexdigest(),
              duration_s=self.duration, expected_audio=True)
        self.started = time.perf_counter()
        self.ended = False

    def step(self):
        c = self.controller
        now = c.robot.getTime()
        if self.phase == "reset":
            if not self.pending:
                self.clips.clear()
                from core.evaluation_report import summarise
                report = summarise(self.runs, self.results)
                (self.folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
                self.run = None
                c.log("evaluation", "finished", runs=len(self.runs), failures=self.failures)
                c.robot.simulationQuit(int(self.failures > 0))
                return False
            self.reset(now)
        elif self.phase == "settle" and now >= self.ready_at:
            if self.run["kind"] == "dialogue":
                try:
                    digest = prepare_dialogue(self.run["condition"])
                except Exception:
                    self.finish("model_setup_failed")
                    return True
                c.log("model", "prepared", digest=digest)
            if self.run["kind"] == "stop":
                c.begin_approach(tuple(c.operator_node.getPosition()[:2]), "come_to_me",
                                 target_id="operator")
                self.phase = "moving"
                self.ready_at = now + 1.5
            else:
                self.begin_input()
        elif self.phase == "moving" and now >= self.ready_at:
            if c.action != "approach" or not c.approach_motion_started or c.stop_detector.stable_count:
                self.finish("missing_motion")
            else:
                self.begin_input()
        elif self.phase == "audio":
            elapsed = time.perf_counter() - self.started
            # One monotonic clock covers input delivery, recognition and response.
            # Record the real boundary even when a partial Stop precedes it.
            while self.audio and (self.frame_index + 1) * FRAME_DURATION_MS / 1000 <= elapsed:
                self.frame_index += 1
                if not self.ended and self.frame_index * FRAME_DURATION_MS / 1000 >= self.duration:
                    c.log("stimulus", "ended")
                    self.ended = True
                    self.end_sim = now
                self.decoder.feed_frame(self.audio.popleft())
            if not self.audio:
                self.phase = "observe"
                if not self.dispatched:
                    self.finish("recognition_missed")
        elif self.phase == "observe":
            terminal = self.outcome(now)
            if terminal:
                self.terminal = terminal
                self.phase = "playback"
                self.ready_at = now + 0.5
        elif self.phase == "playback" and now >= self.ready_at:
            self.finish(self.terminal)
        return True

    def outcome(self, now):
        run = self.run
        seen = {(e["command"], e["outcome"]) for e in self.events}
        if run["kind"] == "approach":
            accepted = [e for e in self.events if e["command"] == "natural_language_navigation"
                        and e["outcome"] == "accepted"]
            if any(e["target_id"] != run["target"] for e in accepted):
                return "wrong_target"
            if ("object_search", "timed_out") in seen or ("approach", "timed_out") in seen:
                return "timeout"
            arrival = next((e for e in self.events if e["command"] == "approach"
                            and e["outcome"] == "arrived"), None)
            finished = arrival["simulated_time_s"] if arrival else now
            if finished - self.end_sim >= 60:
                return "timeout"
            if arrival and accepted:
                return "arrived"
            if ("stop", "commanded") in seen:
                return "aborted"
            if self.controller.action is None:
                return "false_rejection"
        elif run["kind"] == "stop":
            if any(e["command"] == "stop" and e["outcome"] == "confirmed"
                   and e.get("reason") == "command" for e in self.events):
                return "confirmed"
            if now - self.end_sim > 3:
                return "timeout"
        elif run["kind"] == "reject":
            if any(cmd in {"movement", "object_search", "natural_language_navigation"}
                   and state in {"accepted", "started"} for cmd, state in seen):
                return "unexpected_motion"
            return run["expected"] if any(state == run["expected"] for _, state in seen) else "wrong_rejection"
        elif run["kind"] == "expression":
            for channel in ("face_display", "arm_pose"):
                if not any(e["command"] == channel and e.get("emotion") == run["cue"]
                           for e in self.events):
                    return "wrong_expression"
            return "emotion_started"
        elif run["kind"] == "dialogue":
            if ("local_dialogue", "spoken") in seen:
                reply = next(e for e in self.events if e["command"] == "local_dialogue"
                             and e["outcome"] == "spoken")
                boundary = next(e for e in self.events if e["command"] == "stimulus"
                                and e["outcome"] == "ended")
                if reply["monotonic_s"] - boundary["monotonic_s"] >= 60:
                    return "timeout"
                return "spoken"
            if ("local_dialogue", "error") in seen:
                return "model_error"
            if time.perf_counter() - self.started - self.duration >= 60:
                return "timeout"
        return None

    def finish(self, outcome):
        self.controller.finish_interaction("trial_end")
        summary = measure(self.run, self.events, outcome)
        self.results[self.run["run_id"]] = summary
        self.failures += int(not summary["passed"])
        self.controller.log("evaluation", "result", **summary)
        self.controller.tracks(0, 0)
        self.controller.action = None
        self.controller.cancel_pending_dialogue()
        self.phase = "reset"
        self.run = None


def measure(run, events, outcome):
    def first(command, state):
        return next((e for e in events if e["command"] == command and e["outcome"] == state), None)

    boundary = first("stimulus", "ended")
    spoken = first("voice_output", "started")
    requested = first("local_dialogue", "requested")
    reply = first("local_dialogue", "spoken")
    # A dialogue's thinking pose precedes its final coordinated response.
    channels = {}
    for name in run["channels"]:
        state = "started" if name == "voice_output" else "emotion_started"
        hits = [e for e in events if e["command"] == name and e["outcome"] == state]
        if hits:
            channels[name] = hits[-1] if run["kind"] == "dialogue" else hits[0]
    missing = sorted(set(run["channels"]) - channels.keys())
    times = [e["monotonic_s"] for e in channels.values()]
    spread = max(times) - min(times) if not missing and len(times) > 1 else None
    response = spoken
    if run["kind"] == "approach":
        response = first("movement", "started")
    elif run["kind"] == "stop":
        response = first("stop", "commanded")
    latency = response["monotonic_s"] - boundary["monotonic_s"] if response and boundary else None
    stop = first("stop", "confirmed")
    arrived = first("approach", "arrived")
    limit = {"warm": 5, "direct": 2, "cold": 60}[run["condition"]]
    playback = next((e for e in events if e["command"] == "voice_output" and e.get("speaking")
                     and spoken and e["monotonic_s"] >= spoken["monotonic_s"]), None)
    labels = {k: v.get("emotion") for k, v in channels.items() if k != "voice_output"}
    expected_label = reply.get("emotion") if reply else run["cue"]
    labels_match = not expected_label or all(labels.get(k) == expected_label
                                             for k in ("arm_pose", "face_display"))
    if latency is not None:
        latency = round(latency, 6)
    return {
        "observed": outcome, "expected": run["expected"],
        "passed": (outcome == run["expected"] and not missing and labels_match
                   and latency is not None and playback is not None),
        "observed_labels": labels, "expected_label": expected_label,
        "schema_valid": reply.get("schema_valid") if reply else None,
        "dialogue_generation_s": (reply["monotonic_s"] - requested["monotonic_s"]
                                  if reply and requested else None),
        "missing_channels": missing, "response_s": latency, "channel_spread_s": spread,
        "within_response_target": latency <= limit if latency is not None else None,
        "within_coordination_target": spread <= 0.25 if spread is not None else None,
        "stop_sim_s": stop["stopping_time_s"] if stop else None,
        "within_stop_target": stop["stopping_time_s"] <= 0.20 if stop else None,
        "approach_sim_s": (arrived["simulated_time_s"] - boundary["simulated_time_s"]
                           if arrived and boundary else None),
        "speaker_requested": spoken is not None,
        "speaker_playback_reported": playback is not None,
        "playback_response_s": (playback["monotonic_s"] - boundary["monotonic_s"]
                                if playback and boundary else None),
    }
