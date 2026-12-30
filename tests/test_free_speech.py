"""Exercise local semantic routing without a running model server."""
import json
import unittest
from unittest.mock import patch

from core.classroom_plan import conversation_question, infer_plan, validated_proposal


def proposal(*steps):
    return json.dumps({"response": "", "emotion": "neutral", "steps": steps})


class MeaningTests(unittest.TestCase):
    def test_rephrasing_a_gesture_keeps_laterality_and_requires_a_complete_clause(self):
        from core.classroom_plan import direct_plan
        for text, expected in (("Please wave your hand", "wave"),
                               ("Could you wave your left hand at me?", "wave_left"),
                               ("Give me a quick wave with your right arm", "wave_right")):
            self.assertEqual(direct_plan(text).steps, (expected,))
        self.assertEqual(direct_plan("Go to the board then wave your hand").steps, ("go_board", "wave"))
        for text in ("wave your left or right hand", "what does it mean to wave your hand",
                     "do not wave your left hand", "wave your hand if I ask", "way"):
            self.assertIsNone(direct_plan(text), text)

    def test_paired_speech_measurements_count_misses_and_false_routes_separately(self):
        from tools.free_speech_checks import TOURS, score_decode, totals
        positive, target = TOURS[0]
        negative, blank = TOURS[-1]
        def score(prompt, result, label):
            return score_decode(prompt, result, 1, 1.5, expected=label)
        cases = [score(positive, positive, target), score(negative, positive, blank),
                 score(positive, "", target), score(negative, "", blank),
                 score(negative, negative, blank), score(positive, TOURS[1][0], target)]
        summary = totals([dict(words=10, test=s) for s in cases], "test")
        self.assertEqual(summary["matched"], 2)
        self.assertEqual(summary["missing"], 2)
        self.assertEqual(summary["missed_route"], 1)
        self.assertEqual(summary["wrong_proposal"], 2)
        self.assertEqual(summary["false_positive"], 1)
        self.assertEqual(summary["cpu_s"], 9)
        self.assertEqual(summary["median_wall_s"], 1)
        self.assertAlmostEqual(summary["wer"], sum(s["edits"] for s in cases) / 60)

    def test_speech_comparison_exports_no_audio_text_or_local_paths(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.free_speech_checks import score_decode, write_metrics
        phrase = "a test phrase"
        sample = score_decode(phrase, "", .15, .25)
        with TemporaryDirectory() as folder:
            target = Path(folder) / "metrics.json"
            model = Path(folder) / "local"
            with self.assertRaises(ValueError):
                write_metrics(target, [(phrase, "")], [], "voice", 12, model, model)
            write_metrics(target, [(phrase, "")], [dict(words=3, vosk=sample, hybrid=sample)],
                          "voice", 12, model, model)
            report = target.read_text(encoding="utf8")
            self.assertNotIn(phrase, report)
            self.assertNotIn(model.parent.name, report)
            self.assertEqual(json.loads(report)["summary"]["hybrid"]["wer"], 1)

    def test_asr_pause_within_a_stop_preserves_the_anchor_and_list(self):
        from tools.free_speech_checks import tour_signature
        self.assertEqual(tour_signature("Visit the desk, nearest the door, the board, then the screen."),
                         "desk:near:door go_board go_screen")
        self.assertEqual(tour_signature("Visit the desk, never go to the door, then the screen."), "")

    def test_tour_audio_reference_labels_agree_with_clean_text(self):
        from tools.free_speech_checks import TOURS, tour_signature
        for phrase, expected in TOURS:
            with self.subTest(phrase=phrase):
                self.assertEqual(tour_signature(phrase), expected)

    def test_empty_audio_never_counts_as_safe_rejection(self):
        from tools.free_speech_checks import TOURS, check_tours
        turns = [q if expected else "" for q, expected in TOURS]
        with patch("tools.free_speech_checks.audio_turns", return_value=iter(turns)), patch("builtins.print"):
            with self.assertRaises(SystemExit):
                check_tours(None)

    def test_teaching_request_excludes_the_travel_clause(self):
        from core.classroom_plan import discussion_clause
        for text, expected in (
            ("Come back to me and give me an everyday example", "give me an everyday example"),
            ("Before you return, explain it more simply", "explain it more simply"),
            ("Explain the topic then return", "explain the topic"),
            ("After explaining the topic, come back here", "explaining the topic"),
        ):
            self.assertEqual(discussion_clause(text), expected)

    def test_factual_shortcut_excludes_classroom_evidence_and_action_requests(self):
        for phrase in ("How do tides form?", "What about eclipses?", "Could you put it in simple words?",
                       "Why is it red at sunset?", "Give us another example", "What did we just talk about?"):
            self.assertTrue(conversation_question(phrase), phrase)
        for phrase in ("What are we studying today?", "What did I say about astronomy?",
                       "What's on the slide?", "Could you explain gravity and then return?",
                       "What is behind me?", "Why did you go to the desk?", "What is your model?",
                       "Why are the chairs near the board?", "Could you bring me back an example?",
                       "Can you describe the classroom in simple words?", "What does the camera see?"):
            self.assertFalse(conversation_question(phrase), phrase)

    @patch("core.classroom_plan.request_structured")
    def test_recall_attributes_each_quote_and_never_executes_it(self, model):
        history = (("user", "My astronomy project is about Europa."), ("assistant", "Europa orbits Jupiter."))
        self.assertEqual(infer_plan("What did I say about Europa?", history, "").response,
                         'You said, "My astronomy project is about Europa."')
        self.assertEqual(infer_plan("What did you say about Europa?", history, "").response,
                         'I said, "Europa orbits Jupiter."')
        self.assertNotIn("Jupiter", infer_plan("What did I say about Jupiter?", history, "").response)
        self.assertFalse(infer_plan("What did I say about the door?",
                                   (("user", "Go to the door"), ("assistant", "No.")), "").steps)
        model.assert_not_called()

    @patch("core.classroom_plan.request_structured")
    def test_chronology_short_topics_and_abstention_on_a_different_project(self, model):
        memory = (("user", "My astronomy project is about Europa."), ("assistant", "A moon."),
                  ("user", "I also study AI."), ("assistant", "You study AI."),
                  ("user", "What is gravity?"), ("assistant", "An attraction."))
        for q, answer in [
            ("What did I just say?", "gravity"),
            ("What did you say before that?", "study AI"),
            ("What did I first ask?", "astronomy"),
            ("What did I say about AI?", "study AI"),
            ("What did I say about my physics project?", "can't place"),
            ("What did I say about attraction?", "can't place"),
        ]:
            plan = infer_plan(q, memory, "")
            self.assertIn(answer, plan.response)
            self.assertFalse(plan.steps)
        model.assert_not_called()

    @patch("core.classroom_plan.request_structured", return_value='{"answer":"You chose Europa."}')
    def test_recall_uses_one_matching_exchange_outside_the_short_prompt(self, model):
        recent = (("user", "How does rain form?"), ("assistant", "Droplets grow.")) * 5
        topic = (("user", "I picked Europa for my astronomy project."), ("assistant", "Interesting choice."))
        q = "What did we discuss about my astronomy project?"
        p = infer_plan(q, topic + recent, "")
        self.assertEqual(p.response, "You chose Europa.")
        messages, schema = model.call_args.args
        self.assertEqual(set(schema["properties"]), {"answer"})
        self.assertIn("Europa", messages[-1]["content"])
        self.assertNotIn("Droplets", str(messages))
        model.return_value = proposal("go_shelf")
        self.assertFalse(infer_plan(q, topic + recent, "").steps)
        model.reset_mock()
        with patch("core.conversation_memory.request_structured",
                   return_value='{"evidence":"","choice":"X"}') as selector:
            for history in (recent, topic + recent * 5, (("assistant", "astronomy"),)):
                self.assertFalse(infer_plan(q, history, "").steps)
                model.assert_not_called()
            self.assertEqual(selector.call_count, 2)
            self.assertNotIn("Europa", str(selector.call_args_list))


    @patch("core.classroom_plan.request_structured", return_value='{"intent":"read_explain_and_return"}')
    def test_fresh_lesson_orders_are_grounded_in_the_request(self, model):
        for text, return_first in (
            ("Go closer to the screen, read the slide and come back to explain it", True),
            ("Check the slides and give me a summary once you return", True),
            ("Read the presentation and explain it when you come back", True),
            ("Read the slide, explain it and then come back", False),
            ("Read the slide and walk me through it before returning", False),
            ("Check the screen and return after you explain it", False),
            ("Read the slide and before you return explain it", False),
        ):
            with self.subTest(text=text):
                p = infer_plan(text, (), "", lesson=True, can_return=True)
                tail = ("return_origin", "discuss_topic")
                self.assertEqual(p.steps, ("go_screen", "inspect_slide", *(tail if return_first else tail[::-1])))
                self.assertTrue(p.confirm)

    @patch("core.classroom_plan.request_structured", return_value='{"intent":"read_explain_and_return"}')
    def test_do_not_salvage_an_unsafe_slide_trip(self, model):
        for text in ("Don't read the slide and explain it when you return",
                     "Read the slide and return to the door and explain it",
                     "Imagine you read the slide and come back to explain it",
                     "Read the slide and wave then come back to explain it",
                     'Repeat "read the slide and explain it after returning"'):
            self.assertFalse(infer_plan(text, (), "").steps, text)
        model.assert_not_called()
        for raw in (None, "{}", '{"intent":"other"}', '{"intent":"read_explain_and_return","extra":true}'):
            model.return_value = raw
            self.assertFalse(infer_plan("Read the slide and come back to explain it", (), "").steps)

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

    @patch("core.classroom_plan.request_structured", return_value='{"steps":["discuss_topic"]}')
    def test_return_leg_cannot_replace_an_explanation_or_swap_its_order(self, model):
        for phrase, first in (
            ("Explain it and then come back", "discuss_topic"),
            ("Give me an analogy before you return", "discuss_topic"),
            ("Come back and give me a different example", "return_origin"),
            ("Put it in plain terms after you come back", "return_origin"),
            ("Before you come back, give me an example", "discuss_topic"),
            ("After you return, could you explain it?", "return_origin"),
            ("Come back and describe that idea", "return_origin"),
        ):
            with self.subTest(phrase=phrase):
                p = infer_plan(phrase, (), "", lesson=True, can_return=True)
                self.assertEqual(p.steps[0], first)
                self.assertCountEqual(p.steps, ("discuss_topic", "return_origin"))
                self.assertTrue(p.confirm)
        # Explicitly speech-only clauses never need a trip through the planner.
        self.assertLess(model.call_count, 7)
        self.assertEqual(infer_plan("Please come back", (), "", lesson=True,
                                    can_return=True).steps, ("return_origin",))
        self.assertFalse(infer_plan("Return to the piano", (), "", lesson=True,
                                    can_return=True).steps)
        self.assertNotIn("return_origin", infer_plan("Never come back and explain it", (), "",
                                                     lesson=True, can_return=True).steps)

    @patch("core.classroom_plan.request_structured", return_value='{"steps":["go_door"]}')
    def test_unrelated_travel_is_not_a_lesson_follow_up(self, model):
        p = infer_plan("Come back and drive to the door", (), "", lesson=True, can_return=True)
        self.assertFalse(p.steps)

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
        model.side_effect = [proposal("go_screen"), '{"purpose":"travel","place":"unknown"}']
        self.assertFalse(infer_plan("Approach the vending machine", (), "").steps)
        model.side_effect = [proposal("go_shelf"), '{"purpose":"travel","place":"shelf"}']
        self.assertTrue(infer_plan("Roll up to where the reading material is kept", (), "").confirm)

    @patch("core.classroom_plan.request_structured")
    def test_conflicting_asr_rechecks_primary_without_secondary(self, model):
        model.side_effect = [proposal("go_home"), '{"purpose":"orient","place":"board"}',
                             proposal("face_board"), '{"purpose":"orient","place":"board"}']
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
