"""Offline reconstruction and grouping of Webots evaluation events."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from core.evaluation import measure
from core.evaluation_report import summarise
from core.experiment import build_manifest, fingerprint
from tools.d1_report import audit, onset_times, write_report


def sample(group, channel, kind, timestamp):
    return dict(command="interaction_channel", outcome=kind, interaction_id=group,
                channel=channel, wall_time=timestamp, monotonic_s=timestamp)


class ReportTests(unittest.TestCase):
    def test_onsets_exclude_thinking_and_arrival_even_when_one_channel_is_missing(self):
        run = dict(channels=["voice_output", "face_display", "arm_pose"])
        events = [
            dict(command="stimulus", outcome="ended", monotonic_s=10),
            sample(1, "arm", "dispatched", 10),
            sample(1, "arm", "onset", 10.01),
            sample(2, "face", "dispatched", 11),
            sample(2, "face", "onset", 11.01),
            sample(2, "speech", "dispatched", 11.02),
            sample(2, "speech", "onset", 11.04),
            sample(3, "arm", "dispatched", 16),
            sample(3, "arm", "onset", 16.2),
        ]
        row = onset_times(run, events)
        self.assertEqual(row["missing_onsets"], "arm")
        self.assertIsNone(row["sensor_spread_s"])
        self.assertAlmostEqual(row["face_onset_s"], 1.01)
        self.assertAlmostEqual(row["face_request_s"], 1)
        self.assertAlmostEqual(row["speech_request_s"], 1.02)
        self.assertIsNone(row["arm_request_s"])
        events.extend([sample(2, "arm", "dispatched", 11), sample(2, "arm", "onset", 11.19)])
        self.assertAlmostEqual(onset_times(run, events)["sensor_spread_s"], .18)

    def test_single_channel_cannot_establish_coordination(self):
        run = dict(channels=["voice_output"])
        events = [dict(command="stimulus", outcome="ended", monotonic_s=1),
                  sample(1, "speech", "dispatched", 2), sample(1, "speech", "onset", 2.1)]
        row = onset_times(run, events)
        self.assertEqual(row["missing_onsets"], "")
        self.assertIsNone(row["sensor_spread_s"])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        runs = build_manifest()
        self.meta = dict(profile="full", runs=runs, manifest_sha256=fingerprint(runs),
                         experiment_id="test", revision="demo", world_sha256="123",
                         working_tree_modified=False, voice="</script>", dialogue_model="local")
        self.write("manifest.json", self.meta)
        first = runs[0]
        result = measure(first, [], "model_setup_failed")
        self.event = dict(experiment_id="test", run_id=first["run_id"], command="evaluation",
                          outcome="result", **result)
        self.write("events.jsonl", self.event)
        self.write("summary.json", summarise(runs, {first["run_id"]: result}))

    def write(self, name, data):
        (self.folder / name).write_text(json.dumps(data) + "\n", encoding="utf8")

    def test_report_counts_absent_trials_and_escapes_metadata(self):
        _, rows = audit(self.folder)
        self.assertEqual(len(rows), 144)
        self.assertEqual(sum(r["observed"] == "missing_result" for r in rows), 143)
        self.assertFalse(any(r["passed"] for r in rows))
        target = self.folder / "report"
        write_report(self.folder, target, "unspecified")
        page = (target / "TULPAR-validation.html").read_text(encoding="utf8")
        self.assertEqual(page.count("</script>"), 1)
        self.assertNotIn("/*DATA*/", page)
        self.assertNotIn("/*TABLES*/", page)
        self.assertIn("@container", page)
        payload, _ = json.JSONDecoder().raw_decode(page.split("const {meta,rows}=", 1)[1])
        self.assertEqual(payload["rows"], rows)
        self.assertTrue((target / "TULPAR-D1.csv").is_file())

    def test_reject_edited_measurements_mixed_runs_and_unexpected_catalogues(self):
        for event in (dict(self.event, response_s=.1), dict(self.event, experiment_id="wrong")):
            self.write("events.jsonl", event)
            with self.assertRaises(ValueError):
                audit(self.folder)
        self.meta["runs"].pop()
        self.meta["manifest_sha256"] = fingerprint(self.meta["runs"])
        self.write("manifest.json", self.meta)
        with self.assertRaisesRegex(ValueError, "catalogue"):
            audit(self.folder)
