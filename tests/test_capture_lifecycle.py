"""Disconnect and startup checks use no recording device or model weights."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from contextlib import nullcontext

from core.free_speech import SecondPass
from core.microphone import VoskMicrophone


class CaptureTests(TestCase):
    def setUp(self):
        self.mic = VoskMicrophone(Path(__file__).parent, Mock(), Mock(), time_responses=True)
        self.mic.recognizer = Mock()
        self.mic._background = True

    def test_close_while_loading_never_launches_another_decoder(self):
        loading, release = Event(), Event()

        def load(*args):
            loading.set()
            release.wait(3)
            return object()

        worker = SecondPass(Path("."), Path("main"), self.fail, self.fail, short_path=Path("short"))
        with patch("core.free_speech.load_model", side_effect=load) as loader:
            try:
                worker.start()
                self.assertTrue(loading.wait(1))
                worker.start()
                worker.invalidate(close=True)
                worker.wait_for_shutdown(0)
                self.assertTrue(worker.worker.is_alive())
            finally:
                release.set()
                worker.wait_for_shutdown(2)
            self.assertFalse(worker.worker.is_alive())
            worker.start()
            loader.assert_called_once()
            self.assertFalse(worker.ready)
            self.assertIsNone(worker.short_worker)

    def test_stopping_discards_unfinished_audio_and_stays_off(self):
        mic = self.mic
        mic.fragments = ["partial"]
        mic.turn_audio = bytearray(1024)
        mic.stop_frames = [b"partial"]
        mic._audio.put((b"partial", 12., 0))
        mic.stop()
        mic.stop()
        self.assertEqual(mic.connection, "off")
        self.assertFalse(mic.fragments or mic.turn_audio or mic.stop_frames)
        self.assertTrue(mic._audio.empty())

    def test_initialisation_does_not_wait_for_the_native_model(self):
        entered, release = Event(), Event()
        def load():
            entered.set()
            release.wait(3)
        with patch.object(self.mic, "_listen", side_effect=load) as loader:
            try:
                self.mic.begin()
                self.assertTrue(entered.wait(1))
                self.assertEqual(self.mic.connection, "starting")
                self.mic.begin()
                loader.assert_called_once()
            finally:
                release.set()
                self.mic.stop()
            self.assertFalse(self.mic._thread.is_alive())

    @patch("core.microphone.make_voice_gate")
    def test_reopen_reuses_the_model_and_rejects_pre_disconnect_audio(self, gate):
        mic = self.mic
        mic.second_pass = Mock()
        mic.fragments = ["partial"]
        mic.turn_audio = bytearray(1024)
        device = SimpleNamespace(RawInputStream=Mock(side_effect=lambda **args: nullcontext(object())))
        with patch.object(mic._stop, "wait", return_value=False), \
                patch("core.microphone.monotonic", side_effect=[1., 2., 3.]), \
                patch.object(mic, "_consume_stream", side_effect=[OSError("dropped"), None]):
            mic._connect(device)
        self.assertEqual(mic.connection, "ready")
        self.assertFalse(mic.current_capture(1.5))
        self.assertTrue(mic.current_capture(3.1))
        self.assertFalse(mic.fragments)
        self.assertIsNone(mic.turn_audio)
        self.assertTrue(mic.recovering)
        self.assertEqual(device.RawInputStream.call_count, 2)
        mic.second_pass.start.assert_called_once()
        mic.second_pass.invalidate.assert_called_once()
        mic.recognizer.Reset.assert_called_once()

    @patch("core.microphone.make_voice_gate")
    def test_broken_device_has_a_bounded_retry_budget(self, gate):
        device = SimpleNamespace(RawInputStream=Mock(side_effect=OSError("busy")))
        with patch.object(self.mic._stop, "wait", return_value=False), self.assertRaises(OSError):
            self.mic._connect(device)
        self.assertEqual(device.RawInputStream.call_count, 4)
        self.mic._background = False
        with self.assertRaises(OSError):
            self.mic._connect(device)
        self.assertEqual(device.RawInputStream.call_count, 5)

    @patch("core.microphone.make_voice_gate")
    def test_shutdown_while_waiting_never_reopens_the_device(self, gate):
        device = SimpleNamespace(RawInputStream=Mock(side_effect=OSError("busy")))
        with patch.object(self.mic._stop, "wait", return_value=True):
            self.mic._connect(device)
        device.RawInputStream.assert_called_once()
        self.assertFalse(self.mic.current_capture(2.))
