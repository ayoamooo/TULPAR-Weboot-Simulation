"""Checks for the offline evidence exporter. All rows are fictitious unit-test data."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import review_bundle as report


def row(**kw):
    return dict(dict(group="expression", passed=True, response_s=1., limit_s=2.,
                     within_response_target=True, expected_channels="speech, face, arm",
                     speech_onset_s=1., face_onset_s=1.125, arm_onset_s=1.25,
                     channel_spread_s=.125, sensor_spread_s=.25, within_coordination_target=True), **kw)


def stream(samples=report.SAMPLES):
    return {label: dict(microphone=False, paced=True, seed=2901+rate, sapi_rate=rate,
                        snr_db=snr, correct=len(samples), missed=0, extra_events=0, turns=len(samples),
                        rows=[dict(case=c.name, expected=c.expected, observed=c.expected, events=1, ok=True)
                              for c in samples])
            for label, rate, snr in report.CONDITIONS}


class BundleTests(unittest.TestCase):
    def test_camera_replay_checks_pixels_and_cannot_repair_a_missed_live_reading(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional vision extra")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, live = [], {}
            for i, (suite, label, title) in enumerate(report.vision_replay.CASES):
                (root / suite).mkdir(exist_ok=True)
                image = np.full((32, 64, 3), i * 14, np.uint8)
                png = root / suite / ("synthetic-" + label + ".png")
                self.assertTrue(cv.imwrite(str(png), image))
                sha = sha256(cv.cvtColor(image, cv.COLOR_BGR2BGRA).tobytes()).hexdigest()
                rows.append(dict(suite=suite, view=label, expected=title, actual=title,
                                 match=True, wall_s=.5, bgra_sha256=sha))
                live[suite, label] = title if i else None
            evidence = dict(revision="rev", microphone=False, native_child_exited=True,
                            next_read_ok=True, native_cancel_s=.06, blank_rejected=True,
                            unreadable_rejected=True, independent_card="Tidal energy",
                            camera_readings=rows, passed=True)
            with patch.object(report, "live_readings", return_value=(live, [])):
                result = report.check_reader(root, evidence, "rev")
                self.assertTrue(result["frames"][0]["match"])
                self.assertFalse(result["frames"][0]["live_match"])
                for change in (dict(passed=False), dict(native_cancel_s=2), dict(microphone=True),
                               dict(revision="other"), dict(camera_readings=rows[1:])):
                    with self.assertRaises(ValueError):
                        report.check_reader(root, dict(evidence, **change), "rev")
                self.assertTrue(cv.imwrite(str(png), 255-image))
                with self.assertRaisesRegex(ValueError, "frame differs"):
                    report.check_reader(root, evidence, "rev")

    def test_extract_only_recorded_qa_turns_and_reject_a_missing_or_non_synthetic_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def record(suite, lines):
                folder = root / suite
                folder.mkdir(exist_ok=True)
                (folder / "manifest.json").write_text(json.dumps(dict(suite=suite, microphone=False)))
                (folder / "checks.log").write_text("\n".join(lines), encoding="utf8")

            def request(label, words):
                return ["QA synthetic input " + words, "ignore unrelated log records",
                        "QA " + label + " ('go_there',) Shall I go?"]

            record("spatial", request("grounded", "find a chair"))
            record("relative", ["QA first pass unresolved Please repeat."] +
                   request("relative proposal", "visit both"))
            record("tour", request("mid-trip edit", "change it") +
                   request("inserted while blocked", "add a stop"))
            record("trip_voice", request("trip proposal", "read it") +
                   ["QA trip title Example", "QA trip explanation The answer."])
            replies = [f"QA topic Question {i}? 0.8 Reply {i}." for i in range(6)]
            record("conversation", replies + ["QA topic median to dispatch 0.8"])
            result = report.interaction_examples(root)
            self.assertEqual(result["routes"][1]["clarification"], "Please repeat.")
            self.assertEqual(result["routes"][3]["request"], "add a stop")
            self.assertEqual(result["routes"][4]["explanation"], "The answer.")
            self.assertEqual(result["dialogue"][0]["answer"], "Reply 0.")
            self.assertNotIn("unrelated", str(result))
            record("conversation", replies[:-1] + ["QA topic median to dispatch 0.8"])
            with self.assertRaises(ValueError):
                report.interaction_examples(root)
            (root / "tour/manifest.json").write_text(json.dumps(dict(suite="tour", microphone=True)))
            with self.assertRaisesRegex(ValueError, "synthetic"):
                report.interaction_examples(root)

    def test_stills_are_linked_to_actual_measurements_and_their_targets(self):
        shots = {name: i * .1 for i, name in enumerate(report.VIEWS)}
        frames = [dict(at=t, joints=[.23] * 6, command=[.35] * 6) for t in shots.values()]
        motion = dict(shots=shots, frames=frames)
        data = report.sensor_samples(motion)
        self.assertEqual(data[1], [.1] + [.23] * 6 + [.35] * 6)
        for change in (dict(at=0), dict(joints=[0] * 5), dict(command=[float("nan")] * 6)):
            bad = copy.deepcopy(motion)
            bad["frames"][1].update(change)
            with self.assertRaises(ValueError):
                report.sensor_samples(bad)
        shots["wave"] = 1.005
        with self.assertRaises(ValueError):
            report.sensor_samples(motion)

    def test_live_observations_remain_separate_when_the_same_place_is_visited_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suite in ("slide", "alternate", "roundtrip", "memory", "board", "desk"):
                path = root / suite
                path.mkdir()
                messages = ["QA heading Centre The slide title reads Centre. Would you like help?"]
                for view in report.classroom_report.RETURNS.get(suite, ()):
                    label = "I am unsure." if suite == "roundtrip" else f'The text reads “{view}”.'
                    messages.extend(["QA camera response (wall s) 1.123", "QA report " + label])
                (path / "checks.log").write_text("\n".join(messages), encoding="utf8")
            titles, visits = report.live_readings(root)
            self.assertEqual((len(titles), len(visits)), (7, 5))
            self.assertIsNone(titles["roundtrip", "shelf"])
            self.assertEqual(titles["memory", "shelf"], "shelf")
            self.assertEqual(titles["slide", "frame"], "Centre")
            self.assertEqual(visits[2]["elapsed_s"], 1.123)
            (root / "desk/checks.log").write_text("", encoding="utf8")
            with self.assertRaises(ValueError):
                report.live_readings(root)

    def test_motor_request_and_observed_onset_are_distinct_measures(self):
        rows = [
            row(),
            row(arm_onset_s=1.5, sensor_spread_s=.50),
            row(arm_onset_s=None, sensor_spread_s=None),
            row(group="stop", expected_channels="speech", channel_spread_s=None, sensor_spread_s=None,
                within_coordination_target=None, stop_sim_s=.20, within_stop_target=True),
        ]
        values = report.lab_counts(rows)
        self.assertEqual((values["tasks"], values["responses"], values["combined"]), (4, 4, 3))
        self.assertEqual((values["onsets"], values["requests"], values["signals"]), (1, 3, 9))
        self.assertEqual((values["stops"], values["brakes"]), (1, 1))
        self.assertEqual(values["max_onset_ms"], 500.)

    def test_inconsistent_lab_flags_and_missing_evidence_are_rejected(self):
        for item in (row(within_response_target=False), row(response_s=float("nan")),
                     row(channel_spread_s=.51), row(sensor_spread_s=.1), row(arm_onset_s=None),
                     row(group="stop", stop_sim_s=.23, within_stop_target=True)):
            with self.assertRaises(ValueError):
                report.lab_counts([item])

    def test_repeat_and_duplicate_are_not_first_time_successes(self):
        data = stream()
        block = data["stress"]
        block["rows"][2].update(observed="unclear", ok=False)
        block["rows"][3].update(events=2, ok=False)
        block.update(correct=8, extra_events=1)
        res = report.stream_counts(data, report.SAMPLES)
        self.assertEqual((res["total"], res["correct"], res["missed"], res["extra"]), (30, 28, 0, 1))
        self.assertEqual(len(res["exceptions"]), 2)
        data = stream(report.REPHRASES)
        self.assertEqual(report.stream_counts(data, report.REPHRASES)["total"], 18)
        with self.assertRaises(ValueError):
            report.stream_counts(data, report.SAMPLES)

    def test_modified_conditions_and_totals_fail_closed(self):
        cases = stream()
        for change in (dict(microphone=True), dict(paced=False), dict(seed=42), dict(correct=9),
                       dict(snr_db=17), dict(extra_events=-1), dict(missed=2)):
            bad = copy.deepcopy(cases)
            bad["steady"].update(change)
            with self.assertRaises(ValueError):
                report.stream_counts(bad, report.SAMPLES)
        cases["clean"]["rows"].reverse()
        with self.assertRaises(ValueError):
            report.stream_counts(cases, report.SAMPLES)

    def test_one_speech_record_cannot_be_substituted_for_another_build_or_task(self):
        sha = "b" * 40
        item = dict(revision=sha, stimulus_sha256=report.stimulus_hash(report.SAMPLES), blocks=stream())
        self.assertEqual(report.speech_evidence(item, report.SAMPLES, sha)["total"], 30)
        for samples, revision in ((report.SAMPLES, "c"*40), (report.REPHRASES, sha)):
            with self.assertRaises(ValueError):
                report.speech_evidence(item, samples, revision)

    def test_inventory_contains_only_relative_files_and_checksums_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "local"
            (folder / "records").mkdir(parents=True)
            (folder / "index.html").write_text("test page", encoding="utf8")
            (folder / "records/test.json").write_text("{}", encoding="utf8")
            packed = report.package(folder)
            with ZipFile(packed) as data:
                self.assertEqual(set(data.namelist()), {"index.html", "records/test.json", "SHA256SUMS.txt"})
                for line in data.read("SHA256SUMS.txt").decode().splitlines():
                    hash_, path = line.split("  ")
                    self.assertEqual(sha256(data.read(path)).hexdigest(), hash_)
            with self.assertRaises(ValueError):
                report.package(folder)
