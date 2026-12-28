"""Numerical evidence from the classroom must not contain audio or dialogue."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools import classroom_report as report


def turns():
    return [dict(case=name, anchor="recognition" if name == "stop_overlap" else "last_vad_voice",
                 recognition_s=0 if name == "stop_overlap" else .4, turn_to_dispatch_s=.05, speaker_s=.1,
                 voice_to_playback_s=.15 if name == "stop_overlap" else .55,
                 recognition_to_brake_s=.03, speed_at_brake_rad_s=2., brake_to_still_sim_s=.096,
                 voice_to_brake_s=.43, recognition_to_still_s=.15, voice_to_still_s=.55,
                 input_to_hush_s=.25, cue_to_hush_s=.02, unwanted="private text")
            for name in report.TURNS]


def pairs():
    channels = {k: dict(onset=True, wall_latency_s=.1) for k in ("face", "arm", "gaze", "speech")}
    return [dict(panel=enabled, pair=i // 2 + 1, wall_s=3., cpu_ms=52., unique_samples=20 if enabled else 0,
                 events=[dict(kind="greeting", reason="completed", missing_channels=[],
                              wall_onset_spread_s=.03, channels=channels)])
            for i, enabled in enumerate(report.CONDITIONS)]


class ClassroomReportTests(TestCase):
    def test_distinguishes_wheel_samples_from_playback(self):
        source = turns()
        data = report.latency_rows(source)
        self.assertNotIn("unwanted", data[0])
        self.assertNotIn("voice_to_still_s", data[3])
        self.assertEqual(data[4]["brake_to_still_sim_s"], .096)
        self.assertEqual(data[4]["voice_to_still_s"], .55)
        with self.assertRaises(ValueError):
            report.latency_rows(source[:-1])
        for key, number in (("voice_to_still_s", .1), ("recognition_to_still_s", .01),
                            ("voice_to_playback_s", 3), ("recognition_s", math.nan)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                damaged = turns()
                damaged[-1][key] = number
                report.latency_rows(damaged)

    def test_empty_channel_is_never_zero_latency(self):
        data = pairs()
        data[0]["events"][0]["channels"] = dict(data[0]["events"][0]["channels"], arm={"onset": False})
        rows = report.panel_rows(data)
        self.assertIsNone(rows[0]["spread_s"])
        self.assertIsNone(rows[0]["arm"])
        self.assertEqual(rows[1]["spread_s"], .03)
        data[1]["panel"] = False
        with self.assertRaises(ValueError):
            report.panel_rows(data)

    def test_return_distance_cannot_override_the_protocol(self):
        row = dict(visit="board", limit_m=.06, error_m=.032, limit_rad=.1, error_rad=.04)
        self.assertEqual(report.return_rows("board", [row])[0]["error_m"], .032)
        for change in (dict(limit_m=1), dict(error_m=.06), dict(error_rad=.1001), dict(visit="shelf")):
            with self.assertRaises(ValueError):
                report.return_rows("board", [dict(row, **change)])

    def test_export_retains_missing_checks_and_excludes_failed_measurements(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            plan = dict(suites=report.SUITES, sequential=True, microphone=False)
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf8")
            summary = report.campaign_summary(root, report.SUITES)
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            data = report.write_report(root, root)
            self.assertFalse(data["verified"])
            self.assertEqual(len(data["suites"]), 19)
            self.assertEqual(data["returns"], [])
            page = (root / "TULPAR-classroom.html").read_text(encoding="utf8")
            self.assertNotIn("/*DATA*/", page)
            self.assertNotIn("/*TABLES*/", page)
            self.assertIn("@container", page)
            payload, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
            self.assertEqual(payload, data)
            summary["results"][0]["status"] = "failed"
            with patch.object(report, "campaign_summary", return_value=summary):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    report.review(root)
            plan["suites"] = ["latency"]
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "entire"):
                report.review(root)
