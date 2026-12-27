import json
import math
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from core.classroom import Request
from core.classroom_map import Rect
from core.classroom_plan import direct_plan, validated_proposal
from core.dialogue import DialogueError
from core.room_memory import RoomMemory
from core.telemetry import Instruments, snapshot, thumbnail


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.layout = {
            "1L": Rect(0.65, -1.72, 0.31, 0.9),
            "chair_1L_1": Rect(0.076, -2.159, 0.25, 0.22),
        }
        self.memory = RoomMemory(self.layout)

    def move(self, x, y, now):
        self.layout["chair_1L_1"] = Rect(x, y, 0.25, 0.22)
        self.memory.observe(self.layout, now)

    def test_drag_coalesced_and_origin_remembered(self):
        for i in range(15):
            self.move(0.076 - 0.09 * i, -2.159 + 0.12 * i, i * 0.25)
        self.assertEqual(len(self.memory.changes), 0)
        self.memory.observe(self.layout, 4.1)
        self.memory.observe(self.layout, 6.0)
        self.assertEqual(len(self.memory.changes), 1)
        self.assertIn("centre aisle", self.memory.answer("what changed in the room"))
        self.assertIn("door-side desk", self.memory.answer("where was it before"))
        self.assertIn("2.1 metres", self.memory.answer("how far did it move"))

    def test_noise_and_short_lived_edits(self):
        self.move(0.08, -2.15, 1)
        self.move(-1.0, 0.0, 1.25)
        self.move(0.08, -2.15, 1.5)
        self.move(0.08, -2.15, 3)
        self.assertFalse(self.memory.changes)
        self.assertIsNone(self.memory.answer("go to the door"))

    def test_memory_bounded(self):
        for i in range(30):
            self.move(i % 2, 0.0, i)
            self.memory.observe(self.layout, i + 0.6)
        self.assertEqual(len(self.memory.changes), 12)


class InspectionTests(unittest.TestCase):
    def test_permission_and_negation(self):
        for text in ("What are we studying today?", "What's the topic?", "read the slide"):
            plan = direct_plan(text)
            self.assertTrue(plan.confirm)
            self.assertEqual(plan.steps, ("go_screen", "inspect_slide"))
        self.assertIsNone(direct_plan("Don't read the slide"))
        raw = json.dumps({"steps": ["inspect_slide"], "response": "", "emotion": "happy"})
        self.assertTrue(validated_proposal("Which subject is this class covering?", raw).confirm)
        self.assertFalse(validated_proposal("How are you?", raw).steps)
        self.assertFalse(validated_proposal("Don't read the screen", raw).steps)

    @patch("core.classroom.read_heading")
    def test_title_follows_camera_and_fails_closed(self, read):
        job = Request(1, "what are we studying", (), "", (1, 1, bytes(4)), slide=True)
        for text in ("Magnetism", "Motion", "Go to the door", None):
            read.return_value = text
            observed = job.run()
            self.assertEqual(observed.heading, text or "")
            self.assertFalse(observed.steps)

    @patch(
        "core.classroom.request_structured",
        return_value='{"answer":"One example.","steps":["go_door"]}',
    )
    def test_explanations_never_act(self, model):
        with self.assertRaises(DialogueError):
            Request(2, "Yes", (), "", explain="Motion").run()
        response = Request(2, "Could you explain that again?", (), "", explain="Motion").run()
        self.assertFalse(response.steps)
        self.assertIn("Motion", model.call_args.args[0][-1]["content"])


class InstrumentsTests(unittest.TestCase):
    def test_camera_subsample(self):
        cam = MagicMock()
        cam.getWidth.return_value, cam.getHeight.return_value = 4, 4
        cam.getImage.return_value = bytes(range(64))
        self.assertTrue(thumbnail(cam).startswith("iVBOR"))
        cam.getImage.return_value = None
        self.assertIsNone(thumbnail(cam))

    def test_no_conversation_or_invalid_values(self):
        c = MagicMock()
        c.room.drive.key = None
        c.room.drive.route = []
        c.room.drive.lidar.getRangeImage.return_value = [math.inf, 1.3, math.nan]
        c.room.current = None
        c.room.queue = c.room.proposed = []
        c.room.clarify = ""
        c.room.offer = c.room.saved = c.room.waiting_image = False
        c.robot.getTime.return_value = 10.2
        c.gps.getValues.return_value = (1, 2, 3)
        c.imu.getRollPitchYaw.return_value = (0, 0, math.pi)
        c.last_utterance = c.last_heard_text = c.room.topic = "private phrase"
        c.mode = "floor"
        c.emotion = "happy"
        c.emergency_stop = False
        c.dialogue_pending_epoch = None
        c.last_speaker_playback_state = False
        c.commanded_joints = (math.pi/2, 0, math.nan, 0, 0, 0)
        c.pose_sensors = [MagicMock() for _ in range(6)]
        for motor in c.pose_sensors:
            motor.getValue.return_value = math.pi / 4
        row = snapshot(c)
        self.assertEqual(row["joints"], [45]*6)
        self.assertEqual(row["commanded"], [90, 0, None, 0, 0, 0])
        self.assertEqual(row["lidar"], [None, 1.3, None])
        c.room.drive.lidar.getRangeImage.return_value = None
        self.assertEqual(snapshot(c)["lidar"], [])
        self.assertNotIn("private phrase", json.dumps(row, allow_nan=False))

    @patch("core.telemetry.webbrowser.open")
    @patch("core.telemetry.thumbnail", return_value=None)
    @patch("core.telemetry.snapshot", return_value={"time": 1})
    def test_loopback_read_only_and_shutdown(self, *_):
        panel = Instruments()
        client = build_opener(ProxyHandler({}))
        try:
            panel.open(MagicMock())
            self.assertTrue(panel.url.startswith("http://127.0.0.1:"))
            with client.open(panel.url + "state", timeout=3) as res:
                self.assertEqual(json.load(res)["time"], 1)
                self.assertEqual(res.headers["Cache-Control"], "no-store")
            with self.assertRaises(HTTPError) as missing:
                client.open(panel.url + "other", timeout=3)
            with missing.exception:
                self.assertEqual(missing.exception.code, 404)
            with self.assertRaises(HTTPError) as post:
                client.open(panel.url + "state", data=b"stop", timeout=3)
            with post.exception:
                self.assertEqual(post.exception.code, 405)
        finally:
            panel.close()
        self.assertIsNone(panel.server)
        self.assertIsNone(panel.image)
