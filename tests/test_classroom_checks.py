"""The supplementary classroom checks must distinguish an incomplete run from a pass."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools import classroom_checks as checks


class SyntheticTurnTests(TestCase):
    def test_each_suite_synthesises_only_the_turns_it_uses(self):
        for suite in checks.SUITES:
            prompts = checks.fixture_phrases(suite)
            self.assertEqual(len(prompts), len(set(prompts)))
            self.assertTrue(set(prompts) <= set(checks.PHRASES))
        self.assertEqual(checks.fixture_phrases("alternate"), checks.fixture_phrases("slide"))
        self.assertEqual(checks.fixture_phrases("desk"), tuple(checks.PHRASES[i] for i in (8, 10, 15)))
        self.assertEqual(checks.fixture_phrases("latency"), ())

    def test_controller_flushes_the_marker_before_webots_termination(self):
        def complete(controller, step, folder):
            print("QA PASSED", flush=True)
            self.assertEqual((folder / "checks.log").read_text(encoding="utf8"), "QA PASSED\n")
        with TemporaryDirectory() as path, patch.object(checks, "run_checks", side_effect=complete):
            checks.run(None, 32, Path(path))
            with self.assertRaises(FileExistsError):
                checks.run(None, 32, Path(path))

    def test_clarification_uses_fresh_audio_in_one_recogniser_session(self):
        from core.free_speech import SpeechTurn, UnclearSpeech
        from core.speech_timing import TimedTranscript

        with patch.dict(checks.os.environ, QA_ROOT="."), \
                patch("core.microphone.VoskMicrophone") as microphone, \
                patch("core.experiment.synthesise") as speak, \
                patch("core.experiment.frames", side_effect=lambda clip: [clip]):
            listener = microphone.return_value
            listener.second_pass.ready = True
            conflict = TimedTranscript(UnclearSpeech(gesture_conflict=True), 0., .5, .8, "whisper")
            clear = SpeechTurn("nod your head")
            speak.side_effect = [("voice", {"nod": b"first"}), ("voice", {"nod your head": b"second"})]
            def feed(frame):
                microphone.call_args.args[1]({b"first": conflict, b"second": clear}[frame])
            listener.feed_frame.side_effect = feed
            with checks.synthetic_turns(Path("english"), "model") as recognise:
                self.assertIs(recognise("nod", allow_clarification=True), conflict)
                self.assertIs(recognise("nod your head"), clear)
                listener.stop.assert_not_called()
            listener.prepare_decoder.assert_called_once_with("model")
            listener.second_pass.start.assert_called_once_with()
            listener.start.assert_not_called()
            listener.stop.assert_called_once_with()
            self.assertEqual(microphone.call_count, 1)
            self.assertEqual(speak.call_count, 2)

    def test_stray_transcript_fails_the_suite_and_releases_the_decoder(self):
        with patch.dict(checks.os.environ, QA_ROOT="."), \
                patch("core.microphone.VoskMicrophone") as microphone:
            listener = microphone.return_value
            listener.second_pass.ready = True
            with self.assertRaisesRegex(AssertionError, "extra transcript"):
                with checks.synthetic_turns(Path("english"), "model") as recognise:
                    microphone.call_args.args[1]("stale")
                    recognise("another turn")
            listener.stop.assert_called_once_with()


class InterruptionProbeTests(TestCase):
    def test_return_measurement_uses_original_pose_and_wraps_heading(self):
        c = SimpleNamespace(qa_returns=[], gps=SimpleNamespace(getValues=lambda: (2.03, 1.04, 2.5)),
                            imu=SimpleNamespace(getRollPitchYaw=lambda: (0., 0., -math.pi + .01)))
        self.assertAlmostEqual(checks.return_error(c, (2., 1.), "shelf", heading=math.pi - .02), .05)
        self.assertAlmostEqual(c.qa_returns[0]["error_rad"], .03)
        self.assertEqual(c.qa_returns[0]["limit_rad"], .1)
        checks.return_error(c, (2., 1.), "lesson", limit=.08)
        self.assertEqual(c.qa_returns[1]["limit_m"], .08)
        self.assertNotIn("error_rad", c.qa_returns[1])

    def test_wheels_need_three_new_consecutive_stable_samples(self):
        with patch.object(checks.time, "monotonic", side_effect=(10., 11.02, 11.25)):
            probe = checks.InterruptionProbe("outward_change", changing_route=True)
            probe.braking(1., .7)
            self.assertFalse(probe.brake)
            probe.recognised = 11.
            probe.last_voiced = 10.4
            probe.braking(2., 1.2)
            probe.braking(2.01, 0.)
            probe.sample(2., 0.)
            probe.sample(2.032, 0.)
            probe.sample(2.032, 0.)
            probe.sample(2.064, .02)
            self.assertNotIn("brake_to_still_sim_s", probe.row)
            probe.sample(2.096, .06)
            probe.sample(2.128, .01)
            probe.sample(2.160, 0.)
            self.assertNotIn("brake_to_still_sim_s", probe.row)
            probe.sample(2.192, .05)
            probe.sample(2.224, .02)
            self.assertEqual(probe.row["recognition_to_brake_s"], .02)
            self.assertEqual(probe.row["voice_to_brake_s"], .62)
            self.assertEqual(probe.row["voice_to_still_s"], .85)
            self.assertEqual(probe.row["speed_at_brake_rad_s"], 1.2)
            self.assertEqual(probe.row["brake_to_still_sim_s"], .192)
            self.assertEqual(probe.row["recognition_to_still_s"], .25)

    def test_address_cue_is_distinct_from_later_full_transcript(self):
        with patch.object(checks.time, "monotonic", side_effect=(10., 11.04)):
            probe = checks.InterruptionProbe("count_overlap")
            probe.cue = 11.
            probe.interrupted("quiet_for_address")
            probe.interrupted("interrupted")
            probe.recognised = 12.
            probe.braking(1., 0.)
            self.assertEqual(probe.row, dict(case="count_overlap", hush_event="quiet_for_address",
                                             input_to_hush_s=1.04, cue_to_hush_s=.04))


class ClassroomCheckTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        model = self.root / "voice-models/english"
        model.mkdir(parents=True)
        self.folder = self.root / ".tmp/check-panel-abcdef0"
        for name in ("controllers/tulpar_controller/tulpar_controller.py", "worlds/tulpar_aktobe.wbt",
                     "tools/classroom_checks.py", "core/microphone.py", "core/classroom.py",
                     "core/classroom_plan.py", "core/free_speech.py", "core/classroom_spatial.py",
                     "core/classroom_map.py", "core/classroom_drive.py", "core/classroom_tour.py",
                     "core/voice_feedback.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('if __name__ == "__main__": pass', encoding="utf8")
        for name in ("scenarios", "protos"):
            (self.root / name).mkdir()
        for override in (
            patch.object(checks, "__file__", str(self.root / "tools/classroom_checks.py")),
            patch.dict(checks.os.environ, TULPAR_VOSK_MODEL=str(model), TULPAR_LLM_BACKEND="ollama",
                       TULPAR_OLLAMA_URL="http://localhost:11223"),
            patch.object(checks, "uuid4", return_value=SimpleNamespace(hex="abcdef0")),
            patch.object(subprocess, "check_output", side_effect=["revision", b""]),
            patch.object(subprocess, "Popen", return_value=SimpleNamespace(returncode=0, poll=lambda: 0)),
            patch("builtins.print"),
        ):
            override.start()
            self.addCleanup(override.stop)

    def outcome(self):
        return json.loads((self.folder / "outcome.json").read_text(encoding="utf8"))

    def launches(self, *results):
        pending = iter(results)
        def launch(cmd, **kwargs):
            folder = Path(cmd[-1]).parent.parent
            result = next(pending)
            if isinstance(result, Exception):
                raise result
            code, output = result
            (folder / "checks.log").write_text(output, encoding="utf8")
            return subprocess.CompletedProcess(cmd, code, "Terminating.\n")
        return patch.object(subprocess, "run", side_effect=launch)

    def test_manifest_precedes_launch_and_omits_local_paths(self):
        import hashlib
        (self.root / "core/voice_activity.py").write_bytes(b"gate")
        (self.root / "protos/AktobeScreen.proto").write_bytes(b"screen")
        (self.root / "core/ignored.log").write_bytes(b"ignore")
        def launch(*args, **kwargs):
            raw = (self.folder / "manifest.json").read_text(encoding="utf8")
            manifest = json.loads(raw)
            self.assertNotIn("localhost", raw)
            self.assertNotIn(self.root.name, raw)
            self.assertEqual(manifest["panel_order"], list(checks.CONDITIONS))
            self.assertFalse(manifest["microphone"])
            for name in ("classroom_spatial", "classroom_map", "classroom_drive"):
                self.assertEqual(len(manifest["source_sha256"][f"core/{name}.py"]), 64)
            self.assertEqual(manifest["mode"], "realtime")
            files = manifest["source_sha256"]
            self.assertNotIn("core/ignored.log", files)
            self.assertEqual(files["core/voice_activity.py"], hashlib.sha256(b"gate").hexdigest())
            self.assertEqual(files["protos/AktobeScreen.proto"], hashlib.sha256(b"screen").hexdigest())
            self.assertEqual(manifest["bundle_sha256"],
                             hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
            self.assertEqual(len(manifest["source_sha256"]["worlds/tulpar_aktobe.wbt"]), 64)
            (self.folder / "checks.log").write_text("QA PASSED\n", encoding="utf8")
            return subprocess.CompletedProcess(args, 0, "Terminating.\n")

        with patch.object(subprocess, "run", side_effect=launch):
            checks.main("panel")
        self.assertTrue(self.outcome()["passed"])
        self.assertEqual((self.folder / "webots.log").read_text(encoding="utf8"), "Terminating.\n")
        subprocess.Popen.assert_not_called()

    def test_no_success_from_partial_marker(self):
        with self.launches((0, "No QA PASSED marker")):
            with self.assertRaises(SystemExit):
                checks.main("panel")
        self.assertFalse(self.outcome()["passed"])

    def test_launcher_stdout_cannot_replace_missing_controller_log(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "QA PASSED\n")):
            with self.assertRaises(SystemExit):
                checks.main("panel")
        self.assertFalse(self.outcome()["passed"])

    def test_duplicate_controller_markers_cannot_count_as_a_pass(self):
        with self.launches((0, "QA PASSED\nQA PASSED\n")), self.assertRaises(SystemExit):
            checks.main("panel")
        self.assertFalse(self.outcome()["passed"])

    def test_timeout_keeps_incomplete_diagnostics(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(
                [], 240, output=b"QA pair 1")):
            with self.assertRaises(subprocess.TimeoutExpired):
                checks.main("panel")
        self.assertEqual(self.outcome(), {"passed": False, "timeout_s": 240})
        self.assertEqual((self.folder / "webots.log").read_bytes(), b"QA pair 1")

    def test_campaign_preserves_clarification_and_only_allows_the_planned_slide_change(self):
        suites = ("slide", "alternate", "relative")
        (self.root / "protos/AktobeScreen.proto").write_text("lecture.png", encoding="utf8")
        subprocess.check_output.side_effect = ["revision", b""] * len(suites)
        logs = ("QA PASSED", "QA PASSED", "QA clarified with a fresh full utterance\nQA PASSED")
        with self.launches(*[(0, text) for text in logs]):
            folder = checks.run_campaign(self.root, suites)
        report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        self.assertTrue(report["verified"])
        self.assertEqual(report["passed"], 3)
        self.assertTrue(report["results"][2]["clarification"])
        self.assertEqual((folder / "alternate/protos/AktobeScreen.proto").read_text(), "notes.png")
        self.assertEqual((self.root / "protos/AktobeScreen.proto").read_text(), "lecture.png")
        path = folder / "relative/manifest.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        meta["revision"] = "different"
        path.write_text(json.dumps(meta), encoding="utf8")
        self.assertFalse(checks.campaign_summary(folder, suites)["verified"])
        meta["source_sha256"]["core/microphone.py"] = "changed"
        path.write_text(json.dumps(meta), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "manifest"):
            checks.campaign_summary(folder, suites)

    def test_campaign_keeps_failures_and_runs_later_cases(self):
        suites = ("tour", "latency", "panel")
        subprocess.check_output.side_effect = ["revision", b""] * len(suites)
        results = ((1, "QA PASSED"), subprocess.TimeoutExpired([], 240), (0, "QA PASSED"))
        with self.launches(*results), self.assertRaises(SystemExit):
            checks.run_campaign(self.root, suites)
        folder = self.root / ".tmp/classroom-abcdef0"
        report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        self.assertFalse(report["verified"])
        self.assertEqual([r["status"] for r in report["results"]], ["failed", "timeout", "passed"])
        pending = checks.campaign_summary(folder, (*suites, "free"))
        self.assertEqual(pending["results"][-1]["status"], "missing")
        self.assertEqual((pending["passed"], pending["planned"]), (1, 4))

    def test_campaign_cannot_claim_paced_voice_when_webots_ran_in_fast_mode(self):
        with self.launches((0, "QA PASSED")):
            folder = checks.run_campaign(self.root, ("latency",))
        path = folder / "latency/manifest.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        meta["mode"] = "fast"
        path.write_text(json.dumps(meta), encoding="utf8")
        report = checks.campaign_summary(folder, ("latency",))
        self.assertFalse(report["verified"])
        self.assertEqual(report["passed"], 1)
        self.assertIn("timing", report["issues"][0])

    def test_campaign_records_the_preload_request_and_detects_changed_conditions(self):
        with self.launches((0, "QA PASSED")):
            folder = checks.run_campaign(self.root, ("latency",))
        path = folder / "latency/manifest.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        self.assertIs(meta["dialogue_preload"], True)
        self.assertIs(meta["launcher_preload"], True)
        self.assertEqual(subprocess.Popen.call_count, 1)
        self.assertEqual(subprocess.Popen.call_args.args[0][-2:], ["-m", "core.preload"])
        self.assertEqual(subprocess.Popen.call_args.kwargs["cwd"], folder / "latency")
        self.assertEqual(meta["mode"], "realtime")
        self.assertTrue(checks.campaign_summary(folder, ("latency",))["results"][0]["preload_ok"])
        self.assertTrue(checks.campaign_summary(folder, ("latency",))["results"][0]["dialogue_preload"])
        meta["dialogue_preload"] = False
        path.write_text(json.dumps(meta), encoding="utf8")
        self.assertFalse(checks.campaign_summary(folder, ("latency",))["verified"])
        del meta["dialogue_preload"]
        path.write_text(json.dumps(meta), encoding="utf8")
        self.assertNotIn("dialogue_preload", checks.campaign_summary(folder, ("latency",))["results"][0])

    def test_failed_preloader_cannot_label_a_cold_run_as_preloaded(self):
        subprocess.Popen.return_value = SimpleNamespace(returncode=1, poll=lambda: 1)
        with self.launches((0, "QA PASSED")) as launch, self.assertRaises(SystemExit):
            checks.run_campaign(self.root, ("latency",))
        self.assertEqual(launch.call_args.kwargs["env"]["TULPAR_LAUNCH_PRELOAD"], "1")
        folder = self.root / ".tmp/classroom-abcdef0"
        report = checks.campaign_summary(folder, ("latency",))
        self.assertFalse(report["verified"])
        self.assertFalse(report["results"][0]["preload_ok"])
        self.assertEqual(report["results"][0]["status"], "failed")

    def test_optimised_python_cannot_disable_webots_checks(self):
        with patch.dict(checks.os.environ, PYTHONOPTIMIZE="1"), self.assertRaisesRegex(SystemExit, "assertions"):
            checks.main("panel")
