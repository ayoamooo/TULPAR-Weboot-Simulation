"""The supplementary classroom checks must distinguish an incomplete run from a pass."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from tools import classroom_checks as checks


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
            patch.dict(checks.os.environ, TULPAR_VOSK_MODEL=str(model),
                       TULPAR_OLLAMA_URL="http://localhost:11223"),
            patch.object(checks, "uuid4", return_value=SimpleNamespace(hex="abcdef0")),
            patch.object(subprocess, "check_output", side_effect=["revision", b""]),
            patch("builtins.print"),
        ):
            override.start()
            self.addCleanup(override.stop)

    def outcome(self):
        return json.loads((self.folder / "outcome.json").read_text(encoding="utf8"))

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
            return subprocess.CompletedProcess(args, 0, "QA PASSED\n")

        with patch.object(subprocess, "run", side_effect=launch):
            checks.main("panel")
        self.assertTrue(self.outcome()["passed"])

    def test_no_success_from_partial_marker(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, "No QA PASSED marker")):
            with self.assertRaises(SystemExit):
                checks.main("panel")
        self.assertFalse(self.outcome()["passed"])

    def test_timeout_keeps_incomplete_diagnostics(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(
                [], 240, output=b"QA pair 1")):
            with self.assertRaises(subprocess.TimeoutExpired):
                checks.main("panel")
        self.assertEqual(self.outcome(), {"passed": False, "timeout_s": 240})
        self.assertEqual((self.folder / "checks.log").read_bytes(), b"QA pair 1")

    def test_campaign_preserves_clarification_and_only_allows_the_planned_slide_change(self):
        suites = ("slide", "alternate", "relative")
        (self.root / "protos/AktobeScreen.proto").write_text("lecture.png", encoding="utf8")
        subprocess.check_output.side_effect = ["revision", b""] * len(suites)
        logs = ("QA PASSED", "QA PASSED", "QA clarified with a fresh full utterance\nQA PASSED")
        with patch.object(subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, text) for text in logs]):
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
        results = (subprocess.CompletedProcess([], 1, "QA PASSED"), subprocess.TimeoutExpired([], 240),
                   subprocess.CompletedProcess([], 0, "QA PASSED"))
        with patch.object(subprocess, "run", side_effect=results), self.assertRaises(SystemExit):
            checks.run_campaign(self.root, suites)
        folder = self.root / ".tmp/classroom-abcdef0"
        report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        self.assertFalse(report["verified"])
        self.assertEqual([r["status"] for r in report["results"]], ["failed", "timeout", "passed"])
        pending = checks.campaign_summary(folder, (*suites, "free"))
        self.assertEqual(pending["results"][-1]["status"], "missing")
        self.assertEqual((pending["passed"], pending["planned"]), (1, 4))

    def test_optimised_python_cannot_disable_webots_checks(self):
        with patch.dict(checks.os.environ, PYTHONOPTIMIZE="1"), self.assertRaisesRegex(SystemExit, "assertions"):
            checks.main("panel")
