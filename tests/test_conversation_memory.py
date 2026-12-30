import json
import unittest
from unittest.mock import patch

from core.classroom import Request
from core.classroom_plan import infer_plan
from core.conversation_memory import exchanges, semantic_exchange
from core.dialogue import DialogueError


class MemoryTests(unittest.TestCase):
    history = (
        ("user", "Why does an automobile need tyres?"), ("assistant", "They provide grip."),
        ("user", "How do stars form?"), ("assistant", "Gravity compresses gas."),
    )

    def test_pairs_are_bounded_and_do_not_cross_role_gaps(self):
        items = self.history + (("user", "another"), ("system", "ignored"), ("assistant", "answer"))
        self.assertEqual(len(exchanges(items)), 2)
        self.assertEqual(exchanges(items, 1), ())
        self.assertEqual(exchanges(self.history * 24), exchanges(self.history * 10))
        self.assertEqual(exchanges(self.history, 0), ())

    @patch("core.conversation_memory.request_structured")
    def test_selector_sees_only_questions_and_must_quote_the_selected_turn(self, ask):
        pairs = exchanges(self.history)
        ask.return_value = '{"choice":"A","evidence":"automobile"}'
        self.assertEqual(semantic_exchange("cars", pairs), pairs[0])
        self.assertNotIn("provide grip", str(ask.call_args))
        for output in ('{"choice":"B","evidence":"automobile"}', '{"choice":"A","evidence":"mobile"}',
                       '{"choice":"A","evidence":"why"}', '{"choice":"A","evidence":"automobile","steps":["go_door"]}',
                       '{"choice":true,"evidence":"automobile"}', '{"choice":"X","evidence":""}',
                       '{"choice":"Z","evidence":"automobile"}', '[]', 'invalid'):
            ask.return_value = output
            self.assertIsNone(semantic_exchange("cars", pairs))
        ask.side_effect = DialogueError("unavailable")
        self.assertIsNone(semantic_exchange("stars", pairs))

    @patch("core.conversation_memory.request_structured", return_value='{"choice":"A","evidence":"sample"}')
    def test_another_sample_number_is_not_a_substitute(self, ask):
        self.assertIsNone(semantic_exchange("sample 91", (("sample 9", "ok"),)))

    @patch("core.conversation_memory.request_structured",
           return_value='{"choice":"B","evidence":"B. How do stars form?"}')
    def test_a_topic_cannot_steal_a_qualifier_from_another_exchange(self, ask):
        pairs = exchanges(self.history)
        self.assertEqual(semantic_exchange("suns", pairs), pairs[1])
        self.assertIsNone(semantic_exchange("automobile stars", pairs))

    @patch("core.classroom.request_structured", return_value='{"answer":"Tyres reduce slipping."}')
    @patch("core.conversation_memory.request_structured", return_value='{"choice":"A","evidence":"automobile"}')
    def test_topic_paraphrase_feeds_only_one_original_exchange_to_speech(self, select, reply):
        result = Request(1, "Back to cars, why are they useful?", self.history, "").run()
        self.assertFalse(result.steps)
        self.assertIn("provide grip", str(reply.call_args))
        self.assertNotIn("Gravity", str(reply.call_args))
        select.assert_called_once()

    @patch("core.classroom_plan.request_structured", return_value='{"answer":"We talked about tyres."}')
    @patch("core.conversation_memory.request_structured", return_value='{"choice":"A","evidence":"automobile"}')
    def test_speaker_specific_quotes_remain_literal(self, select, reply):
        p = infer_plan("What did I say about cars?", self.history, "")
        self.assertIn("can't place", p.response)
        select.assert_not_called()
        p = infer_plan("What did we discuss about cars?", self.history, "")
        self.assertEqual(p.response, "We talked about tyres.")
        self.assertFalse(p.steps)
        self.assertNotIn("Gravity", json.dumps(reply.call_args.args[0]))
        select.assert_called_once()
