import json
from io import BytesIO
import base64
import os
import unittest
from unittest.mock import patch

from core.dialogue import (
    DialogueError,
    ModelTurn,
    request_structured,
    INTERACTION_SCHEMA,
    DialogueResponse,
    InteractionResponse,
    enforce_spoken_navigation_intent,
    explicit_navigation_interaction,
    generate_local_dialogue,
    generate_local_interaction,
    generate_local_vision_summary,
    parse_dialogue_response,
    parse_interaction_response,
    scene_navigation_interaction,
    warm_local_dialogue,
    warm_local_vision,
)
from core.scene_targets import SCENE_TARGETS
from core.preload import preload


class DialogueValidationTests(unittest.TestCase):
    @patch("core.preload.sleep")
    @patch("core.preload.warm_local_dialogue", side_effect=[False, True])
    def test_launcher_tolerates_local_service_starting(self, warm, sleep):
        self.assertTrue(preload())
        sleep.assert_called_once_with(.4)
        self.assertEqual(warm.call_count, 2)

    @patch("core.preload.monotonic", side_effect=[0., 60.])
    @patch("core.preload.warm_local_dialogue", return_value=False)
    def test_launcher_does_not_retry_a_slow_failed_load(self, warm, clock):
        self.assertFalse(preload())
        warm.assert_called_once_with()

    @patch.dict(os.environ, {"TULPAR_LLM_BACKEND": "ollama", "TULPAR_OLLAMA_URL": "http://127.0.0.1:11434"})
    @patch("core.dialogue.HTTPConnection")
    def test_cancelled_turn_cannot_start_a_retry_or_access_a_remote_endpoint(self, connect):
        turn = ModelTurn()
        with turn.active():
            turn.cancel()
            with self.assertRaisesRegex(DialogueError, "cancelled"):
                request_structured([], {})
            with patch.dict(os.environ, {"TULPAR_OLLAMA_URL": "https://outside.invalid"}):
                with self.assertRaisesRegex(DialogueError, "loopback"):
                    request_structured([], {})
        connect.assert_not_called()

    @patch.dict(os.environ, {"TULPAR_LLM_BACKEND": "llama.cpp", "TULPAR_LLAMACPP_URL": "http://127.0.0.1:8080"})
    @patch("core.dialogue.HTTPConnection")
    def test_turn_connection_rejects_redirects_without_following_them(self, connect):
        client = connect.return_value
        client.getresponse.return_value.__enter__.return_value.status = 307
        with ModelTurn().active(), self.assertRaisesRegex(DialogueError, "HTTP 307"):
            request_structured([], {})
        client.request.assert_called_once()
        client.close.assert_called_once()

    @patch.dict(os.environ, {"TULPAR_LLM_BACKEND": "ollama", "TULPAR_OLLAMA_MODEL": "qwen3:4b"})
    @patch("core.dialogue.urlopen")
    def test_warmup_is_optional_and_has_no_user_content(self, send):
        send.return_value = BytesIO(b'{"done":true}')
        self.assertTrue(warm_local_dialogue())
        self.assertEqual(send.call_args.kwargs["timeout"], 60)
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(set(payload), {"model", "options", "keep_alive", "stream"})
        self.assertEqual(payload["model"], "qwen3:4b")
        send.side_effect = TimeoutError
        self.assertFalse(warm_local_dialogue())

    @patch.dict(os.environ, {"TULPAR_LLM_BACKEND": "llama.cpp"})
    @patch("core.dialogue.urlopen")
    def test_alternative_backend_skips_ollama_warmup(self, send):
        self.assertFalse(warm_local_dialogue())
        send.assert_not_called()

    @patch.dict(os.environ, {"TULPAR_OLLAMA_URL": "http://127.0.0.1.example.com"})
    def test_nonlocal_endpoint_is_rejected_before_connecting(self):
        with self.assertRaisesRegex(DialogueError, "loopback"):
            generate_local_dialogue("hello")

    def test_accepts_only_a_reply_and_supported_emotion(self):
        self.assertEqual(
            parse_dialogue_response('{"response":"Hello there.","emotion":"happy"}'),
            DialogueResponse("Hello there.", "happy"),
        )

    def test_removes_emoji_before_sending_reply_to_speaker(self):
        self.assertEqual(
            parse_dialogue_response('{"response":"Hello 😊!","emotion":"happy"}'),
            DialogueResponse("Hello!", "happy"),
        )

    def test_rejects_actuator_fields(self):
        with self.assertRaises(DialogueError):
            parse_dialogue_response(
                '{"response":"Move forward.","emotion":"neutral","action":"drive"}'
            )

    def test_rejects_unknown_emotions_and_invalid_output(self):
        with self.assertRaises(DialogueError):
            parse_dialogue_response('{"response":"Hi.","emotion":"drive"}')
        with self.assertRaises(DialogueError):
            parse_dialogue_response('{"response":"Hi.","emotion":[]}')
        with self.assertRaises(DialogueError):
            parse_dialogue_response("not json")

    def test_rejects_unhashable_interaction_fields_as_dialogue_errors(self):
        with self.assertRaises(DialogueError):
            parse_interaction_response({
                "response": "Hello.", "emotion": [], "action": "conversation", "target_id": None,
            })
        with self.assertRaises(DialogueError):
            parse_interaction_response({
                "response": "Hello.", "emotion": "neutral", "action": [], "target_id": None,
            })
        with self.assertRaises(DialogueError):
            parse_interaction_response({
                "response": "Going there.", "emotion": "neutral", "action": "move_to_object",
                "target_id": [],
            })

    def test_rejects_empty_and_overlong_replies(self):
        with self.assertRaises(DialogueError):
            parse_dialogue_response('{"response":" ","emotion":"neutral"}')
        with self.assertRaises(DialogueError):
            parse_dialogue_response('{"response":"' + ('x' * 361) + '","emotion":"neutral"}')

    def test_model_cannot_move_without_an_explicit_spoken_target(self):
        result = enforce_spoken_navigation_intent(
            "Tell me what you can do.",
            InteractionResponse("Moving to target-A.", "neutral", "move_to_object", "target-A"),
        )
        self.assertEqual(result.action, "conversation")
        self.assertIsNone(result.target_id)
        self.assertIn("bench", result.response)

    def test_model_target_must_match_the_explicit_spoken_target(self):
        result = enforce_spoken_navigation_intent(
            "Move to the yellow marker.",
            InteractionResponse("Moving to target-B.", "neutral", "move_to_object", "target-B"),
        )
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "target-A")
        self.assertEqual(result.response, "Okay, I will move to the yellow marker now.")

    def test_explicit_matching_target_keeps_the_navigation_proposal(self):
        proposal = InteractionResponse(
            "I am moving to the purple marker.", "thinking", "move_to_object", "target-B"
        )
        result = enforce_spoken_navigation_intent("Drive to the purple marker.", proposal)
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "target-B")
        self.assertEqual(result.response, "Okay, I will move to the purple marker now.")

    def test_registered_scene_objects_are_valid_navigation_targets(self):
        self.assertIn("scene-bench", INTERACTION_SCHEMA["properties"]["target_id"]["enum"])
        proposal = InteractionResponse(
            "What is the target id? (scene-bench)", "thinking", "move_to_object", "scene-bench"
        )
        result = enforce_spoken_navigation_intent("Please drive to the bench.", proposal)
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "scene-bench")
        self.assertEqual(result.response, "Okay, I will move to the bench now.")
        self.assertIn("scene-plant", SCENE_TARGETS)

    def test_registered_target_must_match_the_spoken_object_name(self):
        result = enforce_spoken_navigation_intent(
            "Approach the potted plant.",
            InteractionResponse("Moving to bench.", "neutral", "move_to_object", "scene-bench"),
        )
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "scene-plant")
        self.assertEqual(result.response, "Okay, I will move to the potted plant now.")

    def test_model_cannot_ignore_an_explicit_navigation_request(self):
        result = enforce_spoken_navigation_intent(
            "Go to the yellow marker.",
            InteractionResponse("Hello there.", "happy", "conversation", None),
        )
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "target-A")

    def test_explicit_navigation_is_resolved_without_an_llm_proposal(self):
        result = explicit_navigation_interaction("Go to the potted plant.")
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "scene-plant")
        self.assertIsNone(explicit_navigation_interaction("Tell me about the plant."))

    def test_ambiguous_navigation_gets_local_clarification_without_model(self):
        result = scene_navigation_interaction("Go to that object.")
        self.assertEqual(result.action, "conversation")
        self.assertIn("Which object", result.response)
        self.assertIsNone(scene_navigation_interaction("Tell me about the plant."))

    @patch("core.dialogue.urlopen", side_effect=AssertionError("LLM should not be called"))
    def test_explicit_navigation_does_not_call_local_model(self, mock_urlopen):
        result = generate_local_interaction("Please drive to the bench.")
        self.assertEqual(result.action, "move_to_object")
        self.assertEqual(result.target_id, "scene-bench")
        mock_urlopen.assert_not_called()

    @patch.dict(os.environ, {"TULPAR_LLM_BACKEND": "ollama"})
    @patch("core.dialogue.urlopen")
    def test_open_conversation_uses_reply_schema_without_navigation_fields(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = BytesIO(
            json.dumps({"message": {"content": json.dumps({
                "response": "I can explore the simulated room with you.",
                "emotion": "happy",
            })}}).encode()
        )
        result = generate_local_interaction("What can you do?", scene_state="I am on the tabletop.")
        self.assertEqual(result.action, "conversation")
        self.assertIsNone(result.target_id)
        self.assertIn("explore", result.response)
        payload = json.loads(mock_urlopen.call_args.args[0].data)
        self.assertEqual(payload["format"]["required"], ["response", "emotion"])
        self.assertNotIn("target_id", payload["format"]["properties"])
        system_message = payload["messages"][0]["content"]
        self.assertIn("I am on the tabletop.", system_message)
        self.assertIn("yellow marker", system_message)
        self.assertIn("potted plant", system_message)
        self.assertIn("Do not invent room objects or capabilities", system_message)

    @patch.dict(os.environ, {"TULPAR_OLLAMA_URL": "http://127.0.0.1:11434", "TULPAR_OLLAMA_MODEL": "qwen3:4b"})
    @patch("core.dialogue.urlopen")
    def test_local_request_uses_schema_and_never_receives_motor_tools(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = BytesIO(
            json.dumps({"message": {"content": '{"response":"Nice to meet you.","emotion":"happy"}'}}).encode()
        )
        result = generate_local_dialogue("Hello TULPAR")
        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(result.response, "Nice to meet you.")
        self.assertEqual(payload["model"], "qwen3:4b")
        self.assertEqual(payload["format"]["required"], ["response", "emotion"])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1]["content"], "Hello TULPAR")
        self.assertFalse(payload["think"])
        self.assertTrue(request.full_url.endswith("/api/chat"))
        self.assertEqual(mock_urlopen.call_args.kwargs["timeout"], 90)
        self.assertNotIn("tools", payload)

    @patch.dict(os.environ, {"TULPAR_OLLAMA_URL": "http://127.0.0.1:11434", "TULPAR_VISION_MODEL": "qwen2.5vl:3b"})
    @patch("core.dialogue.urlopen")
    def test_vision_request_sends_frame_only_to_local_model_and_unloads_it(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = BytesIO(
            json.dumps({"message": {"content": "A robot and two markers are visible."}}).encode()
        )
        result = generate_local_vision_summary(b"fake-jpeg-frame")
        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(result, "A robot and two markers are visible.")
        self.assertTrue(request.full_url.startswith("http://127.0.0.1:11434/api/chat"))
        self.assertEqual(payload["model"], "qwen2.5vl:3b")
        self.assertEqual(base64.b64decode(payload["messages"][0]["images"][0]), b"fake-jpeg-frame")
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertEqual(payload["keep_alive"], "0s")


class VisionLoadTests(unittest.TestCase):
    @patch("core.dialogue.urlopen")
    def test_warmup_only_loads_weights(self, send):
        send.return_value.__enter__.return_value.read.return_value = b'{"done":true}'
        with patch.dict("os.environ", {"TULPAR_VISION_MODEL": "test-vision"}):
            self.assertTrue(warm_local_vision())
        self.assertEqual(send.call_args.kwargs["timeout"], 60)
        self.assertEqual(json.loads(send.call_args.args[0].data), {
            "model": "test-vision", "stream": False, "keep_alive": "3m",
            "options": {"num_ctx": 2048},
        })
        send.side_effect = TimeoutError()
        self.assertFalse(warm_local_vision())

    @patch.dict("os.environ", {"TULPAR_OLLAMA_URL": "https://example.org"})
    def test_warmup_rejects_remote_hosts(self):
        self.assertFalse(warm_local_vision())


if __name__ == "__main__":
    unittest.main()
