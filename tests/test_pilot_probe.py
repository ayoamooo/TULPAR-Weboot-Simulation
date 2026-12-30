"""Offline pilot checks with fabricated labels. No local exports or SAPI needed."""
import hashlib
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from research.audio_eval import probe_exports as probe


class ExportProbeTests(unittest.TestCase):
    def test_artifact_and_manifest_must_both_match_the_known_export(self):
        with tempfile.TemporaryDirectory() as target:
            folder = Path(target)
            path = folder / "example.joblib"
            original = b"synthetic placeholder, never unpickled"
            digest = hashlib.sha256(original).hexdigest()
            path.write_bytes(original)
            meta = {"artifacts_sha256": {path.name: digest}}
            with patch.dict(probe.FROZEN, {"tiny": (path.name, digest)}):
                self.assertEqual(probe.checked_bytes(folder, meta, "tiny"), original)
                meta["artifacts_sha256"][path.name] = "0" * 64
                with self.assertRaisesRegex(ValueError, "Unrecognised"):
                    probe.checked_bytes(folder, meta, "tiny")
                replacement = original + b"x"
                path.write_bytes(replacement)
                meta["artifacts_sha256"][path.name] = hashlib.sha256(replacement).hexdigest()
                with self.assertRaisesRegex(ValueError, "Unrecognised"):
                    probe.checked_bytes(folder, meta, "tiny")

    def test_scores_separate_missed_stop_wrong_word_and_false_accepts(self):
        examples = [("stop", "no_turn"), ("up", "down"), ("yes", "yes"),
                    ("_silence_", "stop"), ("_unknown_", "go"), ("_unknown_", "multiple_turns")]
        rows = [dict(expected=expected, pilot=result, pilot_ms=float(i+1))
                for i, (expected, result) in enumerate(examples)]
        result = probe.score(rows, "pilot")
        self.assertEqual(result["keywords"], 3)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["substitutions"], 1)
        self.assertEqual(result["no_turn"], 1)
        self.assertEqual(result["negatives"], 3)
        self.assertEqual(result["false_accepts"], 2)
        self.assertEqual(result["silence_false_accepts"], 1)
        self.assertEqual(result["missed_stops"], 1)
        self.assertEqual(result["false_stops"], 1)
        self.assertEqual(result["multiple_turns"], 1)
        self.assertEqual(result["median_compute_ms"], 3.5)
        self.assertEqual(result["p95_compute_ms"], 6.)
        for t in (math.inf, math.nan, -1.):
            rows[0]["pilot_ms"] = t
            with self.assertRaises(ValueError):
                probe.score(rows, "pilot")
        with self.assertRaises(ValueError):
            probe.score([], "pilot")

    def test_same_sentence_is_paired_across_all_variants(self):
        rows = [dict(sentence=i, label=v, condition=c, compute_ms=.5)
                for i, values in enumerate((("a", "b", "a"), ("a", "b", "b")))
                for (c, _, _), v in zip(probe.CONDITIONS, values, strict=True)]
        report = probe.stability(rows[::-1])
        self.assertFalse(report["emotional_ground_truth"])
        self.assertEqual(report["changed_in_noise"], 2)
        self.assertEqual(report["changed_at_higher_rate"], 1)
        self.assertEqual(report["label_histogram"], {"a": 3, "b": 3})
        for invalid in ([], rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                probe.stability(invalid)

    def test_only_a_whole_isolated_word_matches(self):
        for tokens, expected in (([], "no_turn"), ([" stop "], "stop"),
                                 (["do not stop"], "_unknown_"), (["stop", "go"], "multiple_turns")):
            decoder = Mock()
            self.assertEqual(probe.reference(decoder, tokens, b"\0\0"*320), expected)
            self.assertTrue(decoder.feed_frame.called)

    def test_only_the_original_26_feature_summary_reaches_the_estimator(self):
        model = Mock()
        model.predict.return_value = [1]
        for duration in (1., 4.):
            features = Mock()
            features.__len__ = Mock(return_value=26)
            features.__iter__ = Mock(return_value=iter([0.]*26))
            with patch.object(probe, "pcm16_mono_to_wav", return_value=b"wave"), \
                    patch.object(probe, "mfcc_summary", return_value=features) as extract:
                self.assertEqual(probe.predict(model, ["a", "b"], b"pcm", duration), "b")
                extract.assert_called_once_with(b"wave", target_seconds=duration)
                features.reshape.assert_called_once_with(1, -1)
        model.reset_mock()
        for bad in ([0.]*13, [math.nan]*26):
            with patch.object(probe, "pcm16_mono_to_wav"), \
                    patch.object(probe, "mfcc_summary", return_value=bad), \
                    self.assertRaises(ValueError):
                probe.predict(model, ["a", "b"], b"pcm", 1.)
        model.predict.assert_not_called()
