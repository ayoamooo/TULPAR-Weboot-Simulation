"""Hardware-independent tests of the optional interactive audio path."""
from array import array
from collections import deque
import math
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from core.classroom_plan import room_count_query
from core.free_speech import SecondPass, SpeechTurn, UnclearSpeech, short_model_path, short_utterance
from core.microphone import VoskMicrophone
from core.speech_timing import TimedTranscript
from core.voice_activity import FRAME_BYTES, VoiceActivityGate, VoiceActivityUpdate
from tools.continuous_voice import (REPHRASES, SAMPLES, Sample, capture, classify, clean,
                                    evaluate, sequence, stimulus_hash)


class VoiceStreamTests(unittest.TestCase):
    def test_evidence_tracks_the_exact_utterances_and_rejects_edited_sources(self):
        original = stimulus_hash(SAMPLES)
        self.assertNotEqual(original, stimulus_hash(SAMPLES[::-1]))
        changed = (Sample(SAMPLES[0].name, SAMPLES[0].text, SAMPLES[0].expected, gap=.7), *SAMPLES[1:])
        self.assertNotEqual(original, stimulus_hash(changed))
        root = Path(".")
        sha = "f" * 40
        with patch("tools.continuous_voice.run", return_value={"blocks": 3}) as runner, \
                patch("tools.continuous_voice.subprocess.check_output") as git:
            self.assertEqual(capture(root, SAMPLES), runner.return_value)
            git.assert_not_called()
            git.side_effect = [sha, b"", sha, b""]
            verified = capture(root, SAMPLES, evidence=True)
            self.assertEqual((verified["revision"], verified["stimulus_sha256"]), (sha, original))
            self.assertEqual(verified["blocks"], runner.return_value)
            for replies in ([sha, b"M core/free_speech.py"], [sha, b"", "e"*40, b""],
                            [sha, b"", sha, b"M tools/continuous_voice.py"]):
                git.side_effect = replies
                with self.assertRaises(RuntimeError):
                    capture(root, SAMPLES, evidence=True)

    def test_rephrases_have_distinct_expected_intents_without_changing_original_test(self):
        self.assertEqual((len(SAMPLES), len(REPHRASES)), (10, 6))
        for sample in REPHRASES:
            self.assertEqual(classify(clean(sample.text)), sample.expected)
        turn = TimedTranscript(UnclearSpeech(uncertain_gesture=True), 2., 2.5, 2.6, "vosk")
        result = evaluate([(Sample("gesture", "Wave", "wave"), 1., 2.)], [turn], 0.)
        self.assertFalse(result["correct"] or result["missed"] or result["extra_events"])
        self.assertEqual(result["rows"][0]["observed"], "unclear")

    def test_noisy_single_word_disagreement_can_only_request_a_repeat(self):
        def check(word, constrained, *, noise=True, more=False):
            out = []
            mic = VoskMicrophone(".", out.append, self.fail, time_responses=True)
            mic.second_pass = Mock(ready=True, generation=1)
            mic.turn_generation = 1
            mic.safety_triggered = mic.turn_overflow = False
            mic.noise = Mock(floor=150. if noise else 0.)
            mic.recognizer, mic.stop_decoder = Mock(), Mock()
            mic.turn_audio = b"turn"
            mic.last_voiced_at, mic.endpoint_at = 8., 8.55
            mic.recognizer.Result.return_value = json.dumps({"text": word, "result": [{"conf": .95}]})
            mic.stop_decoder.FinalResult.return_value = json.dumps({"text": constrained})
            mic._finish_segment()
            if more:
                mic.fragments.append({"text": "back", "result": [{"conf": .98}]})
            mic._finish_turn()
            return [event.transcript for event in out]

        self.assertEqual(check("way", "wave"), [UnclearSpeech(uncertain_gesture=True)])
        self.assertEqual(check("way", "wave", noise=False), ["way"])
        self.assertEqual(check("way", "wave", more=True), ["way back"])
        for word in ("stop", "yes", "no", "wait", "pause", "resume", "wave", "not", "nod"):
            self.assertEqual(check(word, "wave" if word != "not" else "nod"), [word], word)
        self.assertEqual(check("why", "[unk]"), ["why"])

    def test_a_model_override_excludes_even_an_installed_short_model(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "voice-models/whisper-base.en"
            folder.mkdir(parents=True)
            with patch.dict("os.environ", TULPAR_WHISPER_MODEL=""):
                self.assertIsNone(short_model_path(tmp))
                for name in ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt"):
                    (folder / name).write_bytes(b"fixture")
                self.assertEqual(short_model_path(tmp), folder)
                (folder / "model.bin").write_bytes(b"")
                self.assertIsNone(short_model_path(tmp))
                (folder / "model.bin").write_bytes(b"fixture")
            with patch.dict("os.environ", TULPAR_WHISPER_MODEL="another model"):
                self.assertIsNone(short_model_path(tmp))
        self.assertTrue(short_utterance(bytes(96000), "a short request"))
        self.assertFalse(short_utterance(bytes(96002), "a short request"))
        self.assertFalse(short_utterance(bytes(500), "a more detailed request with many words"))
        query = "a robot could you tell me how many chairs or in this room"
        self.assertTrue(short_utterance(bytes(130000), query))
        self.assertFalse(short_utterance(bytes(130000), query + " and then go to the door"))
        self.assertTrue(short_utterance(bytes(130000), "could you tell me how many desks or in his classroom"))
        self.assertTrue(short_utterance(bytes(130000), "do you happen to know which exit is closer"))
        self.assertFalse(short_utterance(bytes(130000), "where is it then go straight to it"))
        self.assertFalse(short_utterance(bytes(220000), "where is the bookcase"))

    def test_fast_model_failure_preserves_main_decoder_and_timestamp(self):
        reports, delivered = [], []
        worker = SecondPass(Path("."), Path("main"), delivered.append, reports.append,
                            short_path=Path("brief"))
        worker.pending.put((0, b"clip", "could you wave", (9.1, 9.7), False))
        main, short = object(), object()
        def receive(event):
            delivered.append(event)
            worker.pending.put(None)
        worker.deliver = receive
        with patch("core.free_speech.load_model", side_effect=[main, short]), patch(
            "core.free_speech.transcribe", side_effect=[RuntimeError, "Could you wave"]
        ) as decode:
            worker.run()
        self.assertEqual([call.args[0] for call in decode.call_args_list], [short, main])
        self.assertEqual((delivered[0].last_voiced_at, delivered[0].decoder), (9.1, "whisper"))
        self.assertEqual(len(reports), 1)
        self.assertIsNone(worker.short_path)

    def test_short_model_install_checks_existing_content_without_clobbering(self):
        from tools.install_short_voice import install
        with TemporaryDirectory() as tmp, patch("tools.install_short_voice.urlopen") as fetch:
            bad = Path(tmp) / "config.json"
            bad.write_bytes(b"user file")
            with self.assertRaisesRegex(ValueError, "size"):
                install(Path(tmp))
            self.assertEqual(bad.read_bytes(), b"user file")
            fetch.assert_not_called()

    def test_reference_prompts_are_independent_of_the_decoder(self):
        for sample in SAMPLES:
            self.assertEqual(classify(clean(sample.text.replace("|", " "))), sample.expected)
        cases = (Sample("count", "first|last", "count_desks", .33),)
        clips = {"first": bytes(3200), "last": bytes(1600)}
        dry, times = sequence(clips, None, seed=1, samples=cases)
        wet, other = sequence(clips, 12, seed=9, samples=cases)
        self.assertEqual(times, other)
        self.assertAlmostEqual(times[0][2] - times[0][1], .48)
        self.assertEqual(dry, wet)  # Zero signal power produces no noise.

    def test_early_stop_and_delayed_results_use_audio_time_and_duplicates_count(self):
        spans = [(Sample("stop", "stop", "stop"), 1., 2.),
                 (Sample("approval", "yes", "yes"), 3.5, 4.)]
        early = TimedTranscript("stop", 10+1.8, None, 10+1.9, "vosk")
        later = TimedTranscript("yes", 10+4.06, 10+4.64, 10+6., "vosk")
        summary = evaluate(spans, [later, early], 10)
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(summary["rows"][0]["end_to_recognition_s"], -.1)
        duplicate = evaluate(spans, [early, early], 10)
        self.assertEqual((duplicate["correct"], duplicate["extra_events"], duplicate["missed"]), (0, 1, 1))

    def test_minimum_silence_shortens_only_one_uninterrupted_read_only_turn(self):
        frame = bytes(FRAME_BYTES)
        vad = Mock()
        vad.is_speech.return_value = True
        gate = VoiceActivityGate(vad, activation_speech_frames=1, release_silence_frames=29)
        self.assertTrue(gate.process(frame).started)
        vad.is_speech.return_value = False
        gate.read_only_end = True
        for _ in range(19):
            self.assertFalse(gate.process(frame).ended)
        self.assertTrue(gate.process(frame).early)
        self.assertFalse(gate.read_only_end)
        vad.is_speech.return_value = True
        gate.process(frame)
        gate.read_only_end = True
        gate.process(frame)
        vad.is_speech.return_value = False
        for _ in range(28):
            self.assertFalse(gate.process(frame).ended)
        self.assertFalse(gate.process(frame).early)
        self.assertFalse(gate.active)

    def test_revised_partial_cannot_authorise_action_or_short_yes(self):
        out = []
        mic = VoskMicrophone(".", out.append, self.fail, read_only_query=room_count_query)
        mic.second_pass = Mock(ready=True, generation=1)
        mic.turn_generation = 1
        mic.safety_triggered = mic.turn_overflow = False
        for phrase in ("yes", "go to the desk", "count desks and nod", "how many chairs are there"):
            mic.turn_audio = b"turn"
            mic.fragments = [{"text": phrase, "result": [{"conf": 1.}] * len(phrase.split())}]
            mic._finish_turn(read_only_end=True)
        self.assertEqual(out, [UnclearSpeech()] * 3 + [SpeechTurn("how many chairs are there")])
        mic.second_pass.submit.assert_not_called()

    def test_unfiltered_shortcut_requires_both_decoders_and_can_only_stop(self):
        for raw, grammar, primary, expected in [
            ("stop", "stop", "stuff", ["stop"]),
            ("stop", "stop", "do not", []),
            ("stop", "stop", "start", []),
            ("stop", "stop", "if", []),
            ("stop", "pause", "", []),
            ("go", "go", "", []),
            ("resume", "resume", "", []),
            ("yes", "yes", "", []),
            ("clear emergency stop", "clear emergency stop", "", []),
        ]:
            out = []
            mic = VoskMicrophone(".", out.append, self.fail)
            mic.noise = Mock(floor=230.)
            mic.safety_triggered = False
            mic.voice_gate = Mock()
            mic.voice_gate.process.return_value = VoiceActivityUpdate((b"pcm",), voiced=False)
            mic.recognizer, mic.raw_safety, mic.stop_decoder = Mock(), Mock(), Mock()
            for dec, partial in ((mic.recognizer, primary), (mic.raw_safety, raw), (mic.stop_decoder, grammar)):
                dec.AcceptWaveform.return_value = False
                dec.PartialResult.return_value = json.dumps({"partial": partial})
            mic.feed_frame(b"pcm")
            mic.feed_frame(b"pcm")
            self.assertEqual(out, expected, (raw, grammar, primary))

    def test_original_preroll_reaches_stop_detector(self):
        mic = VoskMicrophone(".", self.fail, self.fail)
        mic.noise = Mock()
        mic.noise.process.side_effect = lambda f: f.upper()
        mic.stop_frames = deque(maxlen=2)
        mic.voice_gate = Mock()
        mic.voice_gate.process.side_effect = (VoiceActivityUpdate(()), VoiceActivityUpdate(()),
                                              VoiceActivityUpdate((b"B", b"C"), started=True))
        mic.stop_decoder = Mock()
        mic.recognizer = Mock()
        mic.recognizer.AcceptWaveform.return_value = False
        mic.recognizer.PartialResult.return_value = "{}"
        for f in (b"a", b"b", b"c"):
            mic.feed_frame(f)
        for recognizer, samples in ((mic.recognizer, [b"B", b"C"]), (mic.stop_decoder, [b"b", b"c"])):
            self.assertEqual([c.args[0] for c in recognizer.AcceptWaveform.call_args_list], samples)

    def test_quiet_signal_gain_is_bounded_and_yields_to_loud_onsets(self):
        from core.voice_noise import StationaryNoise
        filt = StationaryNoise()
        quiet = array("h", (round(140 * math.sin(.12 * i)) for i in range(FRAME_BYTES // 2)))
        for _ in range(8):
            lifted = array("h", filt.process(quiet.tobytes()))
        self.assertGreater(max(lifted), 2 * max(quiet))
        self.assertLessEqual(max(lifted), 4 * max(quiet))
        impulse = array("h", [32767, -32768] + [0] * (len(quiet) - 2))
        self.assertEqual(filt.process(impulse.tobytes()), impulse.tobytes())
        self.assertEqual(filt.process(bytes(FRAME_BYTES)), bytes(FRAME_BYTES))

    def test_noise_filter_bypasses_quiet_input_and_preserves_dynamic_speech_energy(self):
        from core.voice_noise import StationaryNoise
        try:
            filter_ = StationaryNoise()
        except ImportError:
            self.skipTest("Optional NumPy dependency")
        quiet = bytes(FRAME_BYTES)
        for _ in range(35):
            self.assertEqual(filter_.process(quiet), quiet)
        rng = random.Random(8)

        def frame(amplitude=0):
            return array("h", (int(rng.gauss(0, 250) + amplitude * math.sin(i*.3))
                               for i in range(FRAME_BYTES // 2))).tobytes()

        def power(x):
            return sum(v*v for v in array("h", x))
        for _ in range(60):
            raw = frame()
            noise = filter_.process(raw)
        self.assertLess(power(noise), .05 * power(raw))
        speech = frame(3500)
        filter_.process(speech)
        self.assertGreater(power(filter_.process(frame(2000))), .7 * power(speech))
        for _ in range(3):
            filter_.process(quiet)
        self.assertEqual(filter_.floor, 0.)
        self.assertEqual(filter_.process(speech), speech)
        with self.assertRaises(ValueError):
            filter_.process(b"truncated")
