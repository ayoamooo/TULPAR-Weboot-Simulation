import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.classroom import Request, earlier_exchange, revisit_question
from core.classroom_plan import SESSION_MESSAGES
from core.evaluation import SyntheticEvaluation, answer_coverage


class ContinuityTests(unittest.TestCase):
    def test_earlier_subject_outlives_a_run_of_unrelated_questions(self):
        history = (("user", "Why do leaves look green?"), ("assistant", "They contain chlorophyll."))
        history += tuple(pair for i in range(15) for pair in
                         (("user", f"Define number {i}"), ("assistant", f"Definition {i}")))
        question = "Going back to the leaves, why do they change colour?"
        with patch("core.classroom.request_structured",
                   return_value='{"answer":"Chlorophyll breaks down in autumn."}') as llm:
            plan = Request(0, question, history[-SESSION_MESSAGES:], "").run()
        self.assertFalse(plan.steps)
        context = json.loads(llm.call_args.args[0][-1]["content"])
        self.assertIn("chlorophyll", context["previous"])
        self.assertNotIn("Definition", str(context))
        self.assertIsNone(earlier_exchange("icebergs", history))

    def test_topic_change_does_not_capture_a_physical_trip(self):
        for q in ("Go back to the door then wave", "Back to the board, what is on it?",
                  "Going back to the chairs, how many are there?"):
            self.assertIsNone(revisit_question(q))

    def test_followup_keeps_original_question_after_repeated_rephrasing(self):
        history = (("user", "Why is ice slippery?"), ("assistant", "Friction is low."),
                   ("user", "Say it more simply"), ("assistant", "There is little grip."),
                   ("user", "In other words"), ("assistant", "Surfaces slide easily."))
        with patch("core.classroom.request_structured",
                   return_value='{"answer":"Ice has a thin liquid layer."}') as llm:
            Request(0, "Why is that?", history, "").spoken_reply()
        self.assertEqual(json.loads(llm.call_args.args[0][-1]["content"])["prior_question"],
                         history[0][1])

    def test_synthetic_coverage_is_separate_and_contains_no_reply(self):
        self.assertEqual(answer_coverage("dialogue-2", "I walk around the room."), "check_claim")
        self.assertEqual(answer_coverage("dialogue-3", "I can lift boxes."), "check_claim")
        self.assertEqual(answer_coverage("dialogue-4", "I don't have a camera."), "check_claim")
        self.assertEqual(answer_coverage("dialogue-4", "It is sunny."), "check_topic")
        ev = SyntheticEvaluation.__new__(SyntheticEvaluation)
        ev.controller = SimpleNamespace(last_utterance="Wheels move the robot along the floor.")
        ev.run = dict(case_id="dialogue-2", run_id="a", condition="warm", kind="dialogue")
        ev.experiment_id, ev.events = "demo", []
        ev.observe(dict(command="local_dialogue", outcome="spoken"))
        self.assertEqual(ev.events[0]["answer_coverage"], "topic_match")
        self.assertNotIn("Wheels", str(ev.events))
