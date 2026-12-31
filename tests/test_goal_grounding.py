"""Proposals from a language model are untrusted, even after valid JSON."""
import json
import unittest
from unittest.mock import patch

from core.classroom_plan import Plan, grounded_steps, infer_plan, plan_schema, validated_proposal
from tools.language_checks import Probe, evaluate


class GoalGroundingTests(unittest.TestCase):
    def test_a_subgoal_cannot_replace_an_impossible_or_reported_request(self):
        for text in ("Could you grab a folder and go to the exit?",
                     "My colleague wants you to go to the door",
                     "We were discussing whether to go to the exit",
                     "Approach the exit but keep your wheels stationary",
                     "Stay where you are and look at the exit",
                     "Push the chair towards the entrance",
                     "Open the door"):
            with self.subTest(text=text):
                plan = validated_proposal(text, '{"steps":["go_door"]}')
                self.assertFalse(plan.steps)
                self.assertTrue(plan.response)

    def test_motion_floor_and_true_conditions_stay_distinct(self):
        raw = '{"steps":["go_door"]}'
        for text in ("Is it possible for you to go to the door?",
                     "It would help if you could go to the door",
                     "Could you bring me to the door?"):
            self.assertTrue(validated_proposal(text, raw).confirm)
        for text in ("If the door opens go there", "Is the door open?",
                     "It would help if you could wait if I go to the door"):
            self.assertFalse(validated_proposal(text, raw).steps)

    def test_schema_is_bound_to_actual_roles_and_positions(self):
        def allowed(phrase):
            return set(plan_schema(focus=False, lesson=False, phrase=phrase)[1])

        base = allowed("could you surprise me")
        self.assertNotIn("go_moved_chair", base)
        self.assertNotIn("face_3L", base)
        self.assertNotIn("go_focus", base)
        specific = allowed("could you park near the desk in row three by the door")
        self.assertIn("go_3L", specific)
        self.assertNotIn("go_3R", specific)
        self.assertNotIn("go_3L", allowed("the third row"))
        self.assertFalse(any(s.startswith(("go_", "face_")) for s in allowed("which area has daylight")))
        stationary = allowed("remain here and look towards the presentation")
        self.assertIn("face_screen", stationary)
        self.assertFalse(any(s.startswith("go_") or s == "inspect_slide" for s in stationary))
        self.assertNotIn("nod", allowed("signal disagreement with a head gesture"))
        self.assertNotIn("shake", allowed("indicate agreement with a head gesture"))
        attention = allowed("direct your attention towards the whiteboard")
        self.assertIn("face_board", attention)
        self.assertNotIn("inspect", attention)
        self.assertNotIn("go_board", attention)
        self.assertNotIn("look_up", attention)
        self.assertNotIn("face_door", attention)
        self.assertNotIn("locate_board", attention)
        self.assertIn("locate_board", allowed("where should I look at the board"))
        self.assertIn("look_left", allowed("turn towards the left"))
        self.assertNotIn("look_forward", allowed("look at a place where books are kept"))
        self.assertIn("inspect", allowed("look at the board and describe the drawing"))

    @patch("core.classroom_plan.request_structured")
    def test_unrelated_review_cannot_introduce_or_escalate_a_destination(self, model):
        phrase = "position yourself by the source of daylight"
        for review in ("{}", "[]", '{"place":"windows"}',
                       '{"purpose":"travel","place":"door"}',
                       '{"purpose":"travel","place":"windows","extra":true}',
                       '{"purpose":"unsupported","place":"windows"}'):
            model.return_value = review
            self.assertFalse(grounded_steps(phrase, ("go_windows",)))
        model.return_value = '{"purpose":"travel","place":"windows"}'
        self.assertEqual(grounded_steps(phrase, ("locate_windows",)), ("locate_windows",))
        self.assertEqual(grounded_steps(phrase, ("face_windows",)), ("face_windows",))
        model.return_value = '{"purpose":"orient","place":"windows"}'
        self.assertEqual(grounded_steps(phrase, ("go_windows",)), ("face_windows",))
        self.assertFalse(grounded_steps(phrase, ("go_windows", "wave")))

    @patch("core.classroom_plan.request_structured")
    def test_location_review_cannot_retain_a_drive(self, model):
        model.side_effect = [json.dumps({"steps": ["go_shelf"]}),
                             json.dumps({"purpose": "locate", "place": "shelf"})]
        result = infer_plan("Tell me about the place for reading material", (), "")
        self.assertEqual(result.steps, ("locate_shelf",))
        self.assertFalse(result.confirm)

    def test_evaluation_records_an_unwanted_proposal_even_if_it_asks_permission(self):
        probe = Probe("Talk about driving")
        with patch("builtins.print"):
            report = evaluate([probe], planner=lambda *args: Plan(("go_door",), confirm=True))
        self.assertEqual(report["unexpected_effects"], 1)
        self.assertNotIn(probe.phrase, str(report))
        self.assertFalse(Probe("request", "nod").matches(Plan(("nod",))))
