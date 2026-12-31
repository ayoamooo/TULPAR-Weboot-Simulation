import json
import unittest
from unittest.mock import patch

from core.classroom import Request
from core.classroom_plan import Plan
from core.spoken_quality import recycled_answer, reports_unverified_action, spoken_form


class SpokenQualityTests(unittest.TestCase):
    def test_speech_is_plain_and_preserves_the_claim(self):
        self.assertEqual(spoken_form("## **Speed** is not 3.5 m/s."), "Speed is not 3.5 m/s.")
        for sentence in ("I've just reached the door.", "I’m heading to the screen.",
                         "I will now turn left.", "We have parked beside the desk."):
            self.assertTrue(reports_unverified_action(sentence))
        for sentence in ("I can turn in place.", "I have not reached it.", "Heat moves through metal.",
                         "I think the wheels are driven by motors."):
            self.assertFalse(reports_unverified_action(sentence))

    def test_cosmetic_edits_do_not_count_as_a_fresh_explanation(self):
        self.assertTrue(recycled_answer("The ice melts.", "The ice melts!"))
        self.assertTrue(recycled_answer("Short wavelengths scatter more easily in air than long wavelengths.",
                                        "Short wavelengths scatter more easily in the air than long wavelengths."))
        self.assertFalse(recycled_answer("Hot air rises.", "Cold air sinks."))

    @patch("core.classroom.infer_plan")
    @patch("core.classroom.request_structured")
    def test_why_uses_the_original_subject_and_never_dispatches_skills(self, model, planner):
        history = (("user", "What makes rain?"), ("assistant", "Droplets grow."),
                   ("user", "Tell me more"), ("assistant", "Heavy drops fall."))
        model.side_effect = ['{"answer":"Heavy drops fall!"}',
                             '{"answer":"Gravity pulls them down.","steps":["go_door"]}']
        answer = Request(1, "Why?", history, "").run()
        self.assertEqual(answer, Plan(response="Gravity pulls them down."))
        first, retry = [json.loads(call.args[0][1]["content"]) for call in model.call_args_list]
        self.assertEqual(first["prior_question"], "What makes rain?")
        self.assertEqual(retry["statement"], "Heavy drops fall.")
        self.assertNotIn("steps", model.call_args.args[1]["properties"])
        planner.assert_not_called()

    @patch("core.classroom.infer_plan", return_value=Plan(response="I arrived at the door."))
    def test_a_speech_only_response_cannot_report_an_arrival(self, _):
        a = Request(1, "Are we close?", (), "").run()
        self.assertNotIn("arrived", a.response)
        self.assertFalse(a.steps)

    @patch("core.classroom.request_structured", return_value='{"answer":"I will go to the window."}')
    def test_repeated_unverified_claims_have_a_bounded_repair(self, model):
        a = Request(1, "Why does ice float?", (), "").run()
        self.assertEqual(model.call_count, 2)
        self.assertNotIn("window", a.response)
        self.assertFalse(a.steps)
