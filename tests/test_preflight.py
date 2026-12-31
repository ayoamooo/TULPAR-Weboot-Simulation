import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.preflight import has_vosk, server_ready, checks
from core.dialogue import DialogueError


class LaunchTests(unittest.TestCase):
    def test_local_cpu_allowance_is_bounded_on_small_and_large_hosts(self):
        from core.free_speech import decoder_threads
        for cpu, override, result in ((None, "", 1), (2, "4", 1), (6, "", 3),
                                     (16, "2", 2), (24, "0", 4), (16, "-2", 4)):
            with patch("os.cpu_count", return_value=cpu), patch.dict("os.environ", TULPAR_ASR_THREADS=override):
                self.assertEqual(decoder_threads(), result)

    def test_resource_snapshot_needs_neither_audio_nor_a_model_server(self):
        from tools.preflight import resource_summary
        with patch("tools.preflight.urlopen") as network:
            self.assertIn("logical CPUs", resource_summary(Path(".")))
        network.assert_not_called()

    def test_warm_pause_has_a_bounded_local_override(self):
        from core.dialogue import dialogue_residency
        with patch.dict("os.environ", TULPAR_DIALOGUE_KEEP_ALIVE="-1"):
            self.assertEqual(dialogue_residency(), "15m")
        with patch.dict("os.environ", TULPAR_DIALOGUE_KEEP_ALIVE="5m"):
            self.assertEqual(dialogue_residency(), "5m")

    def test_misconfigured_model_never_contacts_remote_service(self):
        with self.assertRaises(DialogueError):
            server_ready({"TULPAR_OLLAMA_URL": "http://example.org"})

    def test_an_incomplete_model_is_not_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.assertFalse(has_vosk(None))
            for filename in ("conf/model.conf", "am/final.mdl"):
                target = path / filename
                target.parent.mkdir()
                target.write_bytes(b"1")
            self.assertTrue(has_vosk(path))
            target.write_bytes(b"")
            self.assertFalse(has_vosk(path))

    def test_quick_check_is_offline(self):
        with patch("tools.preflight.server_ready") as server:
            list(checks(Path("."), {}, True))
            server.assert_not_called()
