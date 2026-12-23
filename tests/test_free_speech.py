"""Exercise local semantic routing without a running model server."""
import json
import unittest
from unittest.mock import patch

from core.classroom_plan import infer_plan, validated_proposal


def proposal(*steps):
    return json.dumps({"response": "", "emotion": "neutral", "steps": steps})


class MeaningTests(unittest.TestCase):
    def test_compact_proposals_and_spoken_answers_are_distinct(self):
        p = validated_proposal("Greet me", '{"steps":["wave"]}')
        self.assertTrue(p.confirm)
        self.assertEqual(p.steps, ("wave",))
        p = validated_proposal("Tell me something", '{"steps":[],"response":"Hi!","emotion":"happy"}')
        self.assertFalse(p.steps)
        self.assertEqual(p.response, "Hi!")

    def test_lesson_return_is_bounded(self):
        from core.dialogue import DialogueError
        raw = '{"steps":["discuss_topic","return_origin"]}'
        with self.assertRaises(DialogueError):
            validated_proposal("Return", raw)
        for question in ("Explain it", "Don't come back", "Return to the piano", "Imagine coming back"):
            self.assertFalse(validated_proposal(question, raw, lesson=True, can_return=True).steps)
        p = validated_proposal("Explain it more simply and come back", raw, lesson=True, can_return=True)
        self.assertEqual(p.steps, ("discuss_topic", "return_origin"))
        self.assertTrue(p.confirm)

    def test_unseen_verbs_do_not_block_an_explicitly_confirmed_proposal(self):
        p = validated_proposal("Would you mind positioning yourself beside the entrance?", proposal("go_door"))
        self.assertEqual(p.steps, ("go_door",))
        self.assertTrue(p.confirm)
        self.assertTrue(validated_proposal("A friendly greeting would be lovely", proposal("wave")).confirm)

    def test_quoted_or_reported_speech_never_authorises_a_plan(self):
        for phrase in ('He told me to go to the door', 'Say "go to the door"', 'Never approach the door'):
            self.assertFalse(validated_proposal(phrase, proposal("go_door")).steps)

    @patch("core.classroom_plan.request_structured")
    def test_no_invented_desks_or_missing_objects(self, model):
        model.return_value = proposal("go_3R")
        self.assertFalse(infer_plan("Go to the piano", (), "").steps)
        model.side_effect = [proposal("go_screen"), '{"place":"unknown"}']
        self.assertFalse(infer_plan("Approach the vending machine", (), "").steps)
        model.side_effect = [proposal("go_shelf"), '{"place":"shelf"}']
        self.assertTrue(infer_plan("Roll up to where the reading material is kept", (), "").confirm)

    @patch("core.classroom_plan.request_structured")
    def test_conflicting_asr_rechecks_primary_without_secondary(self, model):
        model.side_effect = [proposal("go_home"), '{"place":"board"}',
                             proposal("face_board"), '{"place":"board"}']
        text = "Turn towards the writing surface"
        plan = infer_plan(text, (), "", alternative="turn towards the riding surface")
        self.assertEqual(plan.steps, ("face_board",))
        self.assertTrue(plan.confirm)
        self.assertEqual(model.call_args_list[2].args[0][-1]["content"], text)

    @patch("core.classroom_plan.request_structured")
    def test_pronoun_cannot_be_replaced_by_an_invented_desk(self, model):
        model.return_value = proposal("go_3R")
        plan = infer_plan("Make your way over there for me", (), "", referent="shelf")
        self.assertFalse(plan.steps)
        allowed = model.call_args.args[1]["oneOf"][0]["properties"]["steps"]["items"]["enum"]
        self.assertIn("go_focus", allowed)
        self.assertNotIn("go_3R", allowed)

    @patch("core.classroom_plan.request_structured")
    def test_wrong_side_and_wrong_row_are_rejected(self, model):
        model.return_value = proposal("go_3R")
        self.assertFalse(infer_plan("Head for the third desk by the door", (), "").steps)
        self.assertFalse(infer_plan("Head for the second desk by the window", (), "").steps)
        self.assertTrue(infer_plan("Head for the third desk by the window", (), "").confirm)

    @patch("core.classroom_plan.request_structured")
    def test_partial_json_cannot_launch_a_task(self, model):
        model.side_effect = ['{"steps":["go_shelf"]', proposal("wave")]
        plan = infer_plan("I would love a greeting", (), "")
        self.assertTrue(plan.confirm)
        self.assertEqual(plan.steps, ("wave",))

    @patch("core.classroom_plan.request_structured")
    def test_whole_utterance_reaches_model_and_query_cannot_move(self, model):
        model.return_value = proposal("locate_door")
        text = "Could you tell me where the exit is and how close we are?"
        self.assertEqual(infer_plan(text, (), "").steps, ("locate_door",))
        self.assertEqual(model.call_args.args[0][-1]["content"], text)
        self.assertFalse(validated_proposal(text, proposal("locate_door", "go_door")).steps)
