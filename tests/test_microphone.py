from pathlib import Path
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from core.microphone import DEFAULT_MODEL_RELATIVE_PATH, VoskMicrophone, resolve_vosk_model_path


class MicrophoneSetupTests(unittest.TestCase):
    def test_project_local_vosk_model_is_used_without_environment_override(self):
        test_temp_root = Path(__file__).parent.parent / ".tmp"
        test_temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_temp_root) as temporary_directory:
            project = Path(temporary_directory)
            expected = project / DEFAULT_MODEL_RELATIVE_PATH
            expected.mkdir(parents=True)
            self.assertEqual(resolve_vosk_model_path(None, project), expected)

    def test_explicit_model_path_takes_precedence(self):
        explicit = Path("C:/custom/vosk-model")
        self.assertEqual(resolve_vosk_model_path(str(explicit), Path("/unused")), explicit)

    def test_missing_default_model_returns_none(self):
        empty_project = Path(__file__).parent / "__project_without_vosk_model__"
        self.assertFalse(empty_project.exists())
        self.assertIsNone(resolve_vosk_model_path(None, empty_project))

    def test_missing_model_is_reported_before_audio_capture(self):
        missing_model = Path(__file__).parent / "not-installed-vosk-model-fixture"
        self.assertFalse(missing_model.exists())
        listener = VoskMicrophone(missing_model, lambda text: None, lambda error: None)
        with self.assertRaises(FileNotFoundError):
            listener.start()

    def test_microphone_gates_idle_audio_and_delivers_a_completed_utterance(self):
        transcripts = []
        errors = []
        listener = VoskMicrophone(Path(__file__).parent, transcripts.append, errors.append)
        speech = b"\x01" * 640
        silence = b"\x00" * 640

        class FakeRecognizer:
            def __init__(self, model, sample_rate):
                self.received_frames = 0

            def AcceptWaveform(self, frame):
                self.received_frames += 1
                return False

            def PartialResult(self):
                return json.dumps({"partial": ""})

            def Result(self):
                listener._stop.set()
                return json.dumps({"text": "hello tulpar"})

            def Reset(self):
                pass

        class FakeRawInputStream:
            def __init__(self, **kwargs):
                self.callback = kwargs["callback"]

            def __enter__(self):
                # Include idle audio before speech and after the utterance. The
                # gate should pass only the utterance and its endpoint silence.
                frames = [silence] * 10 + [speech] * 12 + [silence] * 24 + [silence] * 10
                self.callback(b"".join(frames), len(frames) * 320, None, None)
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

        class FakeVad:
            def __init__(self, aggressiveness):
                self.aggressiveness = aggressiveness

            def is_speech(self, frame, sample_rate):
                return frame == speech

        class FakeModel:
            def __init__(self, model_path):
                pass

        recognizer = FakeRecognizer(None, 16_000)
        modules = {
            "sounddevice": types.SimpleNamespace(RawInputStream=FakeRawInputStream),
            "webrtcvad": types.SimpleNamespace(Vad=FakeVad),
            "vosk": types.SimpleNamespace(
                KaldiRecognizer=lambda model, sample_rate: recognizer,
                Model=FakeModel,
                SetLogLevel=lambda level: None,
            ),
        }
        with patch.dict(sys.modules, modules):
            listener._listen()

        self.assertTrue(listener._ready.is_set())
        self.assertEqual(transcripts, ["hello tulpar"])
        self.assertEqual(errors, [])
        self.assertEqual(recognizer.received_frames, 40)


if __name__ == "__main__":
    unittest.main()
