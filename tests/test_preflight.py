import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.preflight import has_vosk, server_ready, checks
from core.dialogue import DialogueError


class LaunchTests(unittest.TestCase):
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
