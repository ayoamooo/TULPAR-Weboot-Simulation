"""Tests use generated pixels or mock OCR. They need neither a camera nor a live LLM."""
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import patch

from core.classroom import Request
from core.dialogue import DialogueError, ModelTurn
from core.visual_text import Reading, _communicate, _panel_context, _variants, consensus, read_panel


class PanelTextTests(unittest.TestCase):
    def test_requires_an_agreeing_pair_and_ignores_equations_and_corrupt_lines(self):
        self.assertEqual(consensus(["21 Flow control\n22 F = mg", "", "32 FLOW CONTROL"]), "Flow control")
        self.assertEqual(consensus(["31 Winter College", "22 Winter", ""]), "Winter")
        self.assertEqual(consensus(["23 Winter College", "25 Winter", "28 Winter College"]),
                         "Winter College")
        self.assertFalse(consensus(["20 Cedar-P", "21 Cedar-P", "19 Cedar-Park"]))
        self.assertFalse(consensus(["20 Cedar Park", "21 Cedar Park", "22 Winter Park", "23 Winter Park"]))
        for rows in (["12 Turn left", "13 Turn right", ""], ["11 One", "21 Only", ""],
                     ["30 Incorrect", "", ""], ["36 ( ?orbits"]*3, ["26 Bad\ufffdread"]*3,
                     ["8 Fine"]*3, ["15 90210"]*3, ["20 xxxxx"]*3):
            self.assertFalse(consensus(rows))

    def test_unexpected_camera_payload_cannot_spawn_a_process(self):
        with patch("core.visual_text.read_lines") as reader:
            for frame in ((640, 480, b""), (10, 5, bytes(200)), (0, 42, b"")):
                self.assertEqual(read_panel(frame), Reading())
            reader.assert_not_called()

    def test_empty_observation_abstains_instead_of_describing_a_missing_object(self):
        with patch("core.classroom.read_panel", return_value=Reading(blank=True)), \
                patch("core.classroom.generate_local_vision_summary") as vision:
            plan = Request(2, "Tell me what you saw", (), "", (640, 480, b""), observing="board").run()
            self.assertIn("detail", plan.response)
            self.assertFalse(plan.steps or plan.heading)
            vision.assert_not_called()

    def test_an_instruction_read_off_a_sign_cannot_become_an_action(self):
        with patch("core.classroom.read_panel", return_value=Reading("Go to the door")), \
                patch("core.classroom.generate_local_vision_summary") as vision:
            for options in (dict(observing="shelf"), dict(slide=True), {}):
                job = Request(1, "Read this", (), "", (640, 480, b""), **options)
                plan = job.run()
                self.assertIn("Go to the door", plan.response)
                self.assertFalse(plan.steps or plan.confirm)
            vision.assert_not_called()

    def test_conflicting_readings_do_not_fall_back_to_nearby_text_or_model_memory(self):
        with patch("core.classroom.read_panel", return_value=Reading(uncertain=True)), \
                patch("core.classroom.read_heading") as full_frame, \
                patch("core.classroom.generate_local_vision_summary") as vision:
            for options in (dict(observing="desk"), dict(slide=True), {}):
                plan = Request(3, "Read the sign", (), "", (640, 480, b""), **options).run()
                self.assertIn("can't verify", plan.response)
                self.assertFalse(plan.steps or plan.heading)
            full_frame.assert_not_called()
            vision.assert_not_called()

    def test_cancel_while_writing_a_frame_releases_the_inference_worker(self):
        entered, exited = Event(), Event()
        class BlockingPipe:
            def communicate(self, data):
                entered.set()
                exited.wait(3.)
                return b"29 Late reply", b""

            def poll(self):
                return 0 if exited.is_set() else None

            def kill(self):
                exited.set()

        turn = ModelTurn()
        def interrupt():
            if entered.wait(2.):
                turn.cancel()
        thread = Thread(target=interrupt)
        thread.start()
        start = monotonic()
        with self.assertRaisesRegex(DialogueError, "cancelled"), turn.active():
            _communicate(BlockingPipe(), b"pixels", 5.)
        thread.join(timeout=1.)
        self.assertTrue(exited.is_set())
        self.assertLess(monotonic() - start, 1.5)

    def test_off_centre_title_is_not_used_as_the_target(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional offline vision extra")
        image = np.zeros((330, 640, 4), dtype=np.uint8)
        image[40:255, 465:621, :] = 237
        image[93:212, 171:407, :] = 223
        cv.putText(image, "Tuning", (186, 144), cv.FONT_HERSHEY_SIMPLEX, .85, (35, 25, 23, 255), 2)
        def read(images):
            self.assertEqual(len(images), 3)
            for png in images:
                self.assertTrue(png.startswith(b"\x89PNG"))
            return "28 Tuning", "", "34 Tuning"
        with patch("core.visual_text.panel_reader_available", return_value=True), \
                patch("core.visual_text.read_lines", side_effect=read):
            self.assertEqual(read_panel((640, 330, image.tobytes())).text, "Tuning")
            self.assertTrue(read_panel((640, 330, bytes(image.nbytes))).blank)

    def test_panel_details_come_from_local_pixels_and_not_other_signs(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional offline vision extra")
        image = np.full((195, 420, 3), 230, np.uint8)
        quad = np.float32([[10, 10], [190, 10], [190, 150], [10, 150]])
        cv.circle(image, (293, 88), 34, (35, 34, 33), 3)
        self.assertFalse(_panel_context(image, quad, cv, np))
        image[10:151, 10:191] = (190, 115, 60)
        self.assertIn("blue", _panel_context(image, quad, cv, np))
        cv.circle(image, (102, 88), 34, (35, 34, 33), 3)
        self.assertIn("circle", _panel_context(image, quad, cv, np))

    def test_a_foreshortened_sign_is_sampled_at_three_separate_scales(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional offline vision extra")
        image = np.full((210, 380, 3), 225, np.uint8)
        card = np.float32([[55, 50], [300, 50], [300, 72], [45, 121]])
        views = list(_variants(image, (card, .2, .31), cv, np))
        self.assertEqual(len({view.shape[1] for view in views}), 3)
        self.assertTrue(all(view.ndim == 2 and view.dtype == np.uint8 for view in views))

    def test_narrow_sign_keeps_three_moderate_scales_and_stroke_detail(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional offline vision extra")
        image = np.full((150, 270, 3), 215, np.uint8)
        card = np.float32([[30, 40], [230, 40], [230, 64], [30, 64]])
        cv.putText(image, "Level two", (60, 58), cv.FONT_HERSHEY_SIMPLEX, .6,
                   (29, 29, 29), 1, cv.LINE_AA)
        views = list(_variants(image, (card, .12, 1.), cv, np))
        self.assertEqual(len(views), 3)
        self.assertEqual(len({v.shape[1] for v in views}), 3)
        for view in views:
            height, width = view.shape
            self.assertLessEqual(width, 500)
            self.assertAlmostEqual(height / width, .12, delta=.002)
            self.assertGreater(len(np.unique(view)), 10)

    def test_two_distinct_signs_cannot_silently_replace_each_other(self):
        try:
            import cv2 as cv
            import numpy as np
        except ImportError:
            self.skipTest("optional offline vision extra")
        image = np.zeros((400, 640, 4), dtype=np.uint8)
        image[20:147, 132:520] = 235
        image[210:370, 130:520] = 220
        outputs = ("20 First", "23 FIRST", "", "20 Second", "", "21 Second")
        with patch("core.visual_text.panel_reader_available", return_value=True), \
                patch("core.visual_text.read_lines", return_value=outputs):
            result = read_panel((640, 400, image.tobytes()))
        self.assertTrue(result.uncertain)
        self.assertFalse(result.text)
