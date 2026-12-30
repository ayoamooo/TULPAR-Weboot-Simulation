import unittest

from core.command_policy import (
    CommandDecision,
    allow_action,
    explicit_navigation_target,
    is_scene_navigation_request,
    parse_spoken_command,
    strip_conversation_wake_word,
)
from core.scene_targets import target_search_state, validate_scene_navigation
from core.voice_feedback import (
    estimate_robot_speech_duration_s,
    format_recent_transcript,
    should_suppress_during_robot_speech,
)


class CommandPolicyTests(unittest.TestCase):
    def test_conversation_wake_word_is_removed_before_dialogue(self):
        self.assertEqual(
            strip_conversation_wake_word("Hey TULPAR, what can you do?"),
            "what can you do?",
        )

    def test_unaddressed_conversation_has_no_wake_word(self):
        self.assertIsNone(strip_conversation_wake_word("What can you do?"))

    def test_wake_word_only_phrase_returns_empty_dialogue_text(self):
        self.assertEqual(strip_conversation_wake_word("Tulpar!"), "")

    def test_only_report_commands_start_floor_motion(self):
        self.assertEqual(parse_spoken_command("come to me").action, "approach_operator")
        self.assertEqual(parse_spoken_command("go to that marker").action, "conversation")
        self.assertEqual(parse_spoken_command("Could you drive anywhere you like?").action, "conversation")

    def test_stop_has_priority_in_every_mode(self):
        stop = parse_spoken_command("TULPAR, stop")
        self.assertEqual(stop, CommandDecision("stop"))
        self.assertTrue(allow_action(stop, "tabletop", True))

    def test_emergency_release_is_reachable_after_announcement(self):
        phrase = "clear emergency stop"
        self.assertTrue(allow_action(parse_spoken_command(phrase), "floor", True))
        self.assertFalse(should_suppress_during_robot_speech(
            phrase, False, 5.0, last_utterance="Emergency stop active."
        ))
        self.assertFalse(should_suppress_during_robot_speech("Hey Tulpar, stop please", True, 0.1))
        self.assertFalse(allow_action(parse_spoken_command("come to me"), "floor", True))

    def test_compound_or_conditional_destinations_do_not_move(self):
        for request in ("Go to the bench or the door", "Go to the plant if I say so",
                        "Go to the yellow or purple marker", "Drive to the bench and stop"):
            self.assertIsNone(explicit_navigation_target(request))
        self.assertEqual(explicit_navigation_target("Could you move next to the bench please?"),
                         "scene-bench")

    def test_tabletop_mode_blocks_movement(self):
        movement = parse_spoken_command("come here")
        self.assertFalse(allow_action(movement, "tabletop", False))
        self.assertTrue(allow_action(movement, "floor", False))

    def test_emergency_stop_blocks_new_movement(self):
        movement = parse_spoken_command("go to marker")
        self.assertFalse(allow_action(movement, "floor", True))

    def test_emotion_request_stays_within_allowed_palette(self):
        self.assertEqual(parse_spoken_command("show happy"), CommandDecision("emotion", "happy"))
        self.assertEqual(parse_spoken_command("show terrified").action, "conversation")

    def test_navigation_target_resolves_named_objects_in_scene(self):
        self.assertEqual(explicit_navigation_target("Please drive to the bench."), "scene-bench")
        self.assertEqual(explicit_navigation_target("Approach the potted plant."), "scene-plant")
        self.assertEqual(explicit_navigation_target("Move near the yellow marker."), "target-A")
        self.assertEqual(explicit_navigation_target("Go to the purple target."), "target-B")

    def test_navigation_target_rejects_vague_or_multiple_objects(self):
        self.assertIsNone(explicit_navigation_target("Go to that object."))
        self.assertIsNone(explicit_navigation_target("Go to the bench or plant."))
        self.assertIsNone(explicit_navigation_target("Tell me about the bench."))
        self.assertTrue(is_scene_navigation_request("Go to that object."))
        self.assertTrue(is_scene_navigation_request("Go to the bench or plant."))
        self.assertFalse(is_scene_navigation_request("Tell me about the bench."))

    def test_navigation_target_rejects_negated_or_non_direct_statements(self):
        self.assertIsNone(explicit_navigation_target("Do not go to the bench."))
        self.assertIsNone(explicit_navigation_target("Don't approach the potted plant."))
        self.assertIsNone(explicit_navigation_target("I might go to the bench later."))

    def test_scene_navigation_requires_matching_visible_target_and_floor_mode(self):
        self.assertIsNone(validate_scene_navigation(
            "Please drive to the bench.", "scene-bench", "floor", False,
            {"scene-bench"}, 0.4,
        ))
        self.assertEqual(validate_scene_navigation(
            "Please drive to the bench.", "scene-bench", "floor", False,
            {"scene-plant"}, 0.4,
        ), "target_not_visible")
        self.assertEqual(validate_scene_navigation(
            "Please drive to the bench.", "scene-bench", "tabletop", False,
            {"scene-bench"}, 0.4,
        ), "rejected_tabletop")
        self.assertEqual(validate_scene_navigation(
            "Do not approach the bench.", "scene-bench", "floor", False,
            {"scene-bench"}, 0.4,
        ), "intent_not_explicit")

    def test_scene_navigation_rejects_stale_vision_and_emergency_stop(self):
        args = ("Approach the potted plant.", "scene-plant", "floor", False,
                {"scene-plant"})
        self.assertEqual(validate_scene_navigation(*args, 1.26), "recognition_frame_stale")
        self.assertEqual(
            validate_scene_navigation(args[0], args[1], args[2], True, args[4], 0.1),
            "rejected_emergency_stop",
        )

    def test_object_search_requires_fresh_visibility_and_has_a_timeout(self):
        self.assertEqual(target_search_state(False, False, "floor", False, 1.0), "searching")
        self.assertEqual(target_search_state(True, False, "floor", False, 1.0), "searching")
        self.assertEqual(target_search_state(True, True, "floor", False, 1.0), "found")
        self.assertEqual(target_search_state(False, True, "floor", False, 9.9), "searching")
        self.assertEqual(target_search_state(False, True, "floor", False, 10.0), "not_found")
        self.assertEqual(target_search_state(True, True, "tabletop", False, 1.0), "rejected_tabletop")
        self.assertEqual(target_search_state(True, True, "floor", True, 1.0), "rejected_emergency_stop")

    def test_robot_speech_echo_is_suppressed_except_immediate_safety_commands(self):
        self.assertTrue(should_suppress_during_robot_speech("hello there", True, 0.0))
        self.assertTrue(should_suppress_during_robot_speech("go to the bench", False, 0.4))
        self.assertFalse(should_suppress_during_robot_speech("go to the bench", False, 0.9))
        self.assertFalse(should_suppress_during_robot_speech("stop", True, 0.0))
        self.assertFalse(should_suppress_during_robot_speech("emergency stop", False, 0.2))

    def test_recent_tulpar_echo_is_suppressed_after_speaker_status_clears(self):
        self.assertTrue(should_suppress_during_robot_speech(
            "hello I am Tulpar", False, 4.0,
            last_utterance="Hello, I am TULPAR. Your friendly virtual robot.",
        ))

    def test_human_phrase_not_matching_tulpar_echo_is_not_suppressed(self):
        self.assertFalse(should_suppress_during_robot_speech(
            "please drive to the bench", False, 4.0,
            last_utterance="Hello, I am TULPAR. Your friendly virtual robot.",
        ))

    def test_recent_echo_matching_does_not_swallow_safety_commands(self):
        self.assertFalse(should_suppress_during_robot_speech(
            "stop", False, 4.0, last_utterance="Stop and listen to me."
        ))

    def test_robot_speech_guard_duration_is_bounded(self):
        self.assertGreaterEqual(estimate_robot_speech_duration_s("Hi"), 0.8)
        self.assertGreater(estimate_robot_speech_duration_s("TULPAR is ready. Please speak."), 2.0)
        self.assertEqual(estimate_robot_speech_duration_s("hello " * 200), 30.0)

    def test_recent_transcript_is_visible_only_for_a_short_window(self):
        self.assertEqual(
            format_recent_transcript("Go to the bench", 10.0, 12.0),
            "HEARD: Go to the bench",
        )
        self.assertEqual(
            format_recent_transcript("Go to the bench", 10.0, 18.1),
            "MICROPHONE: listening",
        )

    def test_transcript_overlay_is_bounded_and_hides_when_input_is_unavailable(self):
        long_transcript = "word " * 40
        result = format_recent_transcript(long_transcript, 1.0, 1.0, max_chars=20)
        self.assertEqual(result, "HEARD: word word word wo...")
        self.assertEqual(
            format_recent_transcript("hello", 1.0, 1.0, available=False),
            "MICROPHONE: unavailable",
        )


if __name__ == "__main__":
    unittest.main()
