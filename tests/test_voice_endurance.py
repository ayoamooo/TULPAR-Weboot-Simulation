"""The long-running experiment is opt-in. These checks use no speech model."""
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from tools import voice_endurance as bench


class EnduranceTests(TestCase):
    def test_order_is_repeatable_and_every_condition_appears_once(self):
        matrix = bench.matrix()
        self.assertEqual(matrix, bench.matrix())
        self.assertEqual(len(set(matrix)), 100)
        self.assertEqual(len(matrix), 100)
        for index, count in enumerate((5, 5, 4)):
            self.assertEqual(len({row[index] for row in matrix}), count)

    def test_correct_latency_excludes_misses_and_counts_duplicate_events(self):
        rows = [dict(turns=3, missed=1, extra_events=1, correct=1, rows=[
            dict(ok=False, end_to_recognition_s=None),
            dict(ok=True, end_to_recognition_s=.61),
            dict(ok=False, end_to_recognition_s=.2)])]
        totals = bench.summarise(rows)
        self.assertEqual((totals["median_s"], totals["p95_s"]), (.61, .61))
        self.assertEqual((totals["correct"], totals["missed"], totals["extra_events"]), (1, 1, 1))
        self.assertIsNone(bench.summarise([])["p95_s"])

    def test_failed_planner_calls_are_visible(self):
        done = Mock()
        done.wait.side_effect = [False, True]
        rows = []
        stream = StringIO()
        with patch.object(bench, "infer_plan", side_effect=TimeoutError("private detail")):
            bench.exercise_planner(done, stream, rows)
        self.assertEqual(rows[0]["error"], "TimeoutError")
        self.assertFalse(rows[0]["ok"])
        self.assertNotIn("private detail", stream.getvalue())

    def test_incomplete_attempt_keeps_its_records_and_cannot_replace_a_run(self):
        def partial(root, conditions, *, samples, seeds, on_block):
            label = conditions[0][0]
            on_block(label, dict(seed=seeds[label]))
            return {}

        with TemporaryDirectory() as temp, patch.object(bench.voice, "run", side_effect=partial):
            folder = Path(temp) / "attempt"
            with self.assertRaises(RuntimeError):
                bench.measure(Path(temp), folder, 2, planner=False)
            self.assertFalse((folder / "summary.json").exists())
            self.assertEqual(json.loads((folder / "voice.jsonl").read_text())["seed"], bench.matrix()[0][0])
            with self.assertRaises(FileExistsError):
                bench.measure(Path(temp), folder, 1, planner=False)
            with self.assertRaises(ValueError):
                bench.measure(Path(temp), folder, 0, planner=False)
