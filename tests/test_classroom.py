"""Regression checks using the exported classroom layout, without a running simulator."""

import json
import math
import re
import unittest
from itertools import permutations
from pathlib import Path
from queue import Queue
from unittest.mock import MagicMock, patch

from core.classroom import (
    INTRO_REQUEST,
    SLIDE_FOV, Classroom, Request, crop_camera_frame, encode_camera, heading_from_lines, inspection_caption, qualitative_caption,
)
from core.classroom_drive import scan_obstacles
from core.classroom_map import (
    FURNITURE,
    LABELS,
    START,
    Place,
    Grid,
    Rect,
    landmarks,
    read_furniture,
    steering,
)
from core.classroom_plan import (
    Plan,
    destination,
    direct_plan,
    infer_plan,
    validated_proposal,
)
from core.classroom_tour import best_order
from core.command_policy import parse_spoken_command
from core.dialogue import DialogueError
from core.range_safety import RangeSafetyMonitor
from core.room_memory import Observation
from core.voice_feedback import should_suppress_during_robot_speech


def world_nodes():
    world = (Path(__file__).resolve().parents[1] / "worlds" / "tulpar_aktobe.wbt").read_text(
        encoding="utf8"
    )
    result = {}
    for name, _, _ in FURNITURE.values():
        fields = re.search(rf"DEF {name} [^{{]+{{([^}}]+)}}", world)[1]
        x, y = map(float, re.search(r"translation (\S+) (\S+)", fields).groups())
        yaw = float(fields.partition("rotation 0 0 1 ")[2] or 0)
        co, si = math.cos(yaw), math.sin(yaw)
        node = MagicMock()
        node.getPosition.return_value = (x, y, 0)
        node.getOrientation.return_value = (co, -si, 0, si, co, 0, 0, 0, 1)
        result[name] = node
    return result


class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nodes = world_nodes()
        cls.rects = read_furniture({key: nodes[name] for key, (name, _, _) in FURNITURE.items()})
        cls.places = landmarks(cls.rects)
        cls.grid = Grid(cls.rects.values())

    def test_pruned_approaches_match_an_exhaustive_search(self):
        from core.classroom_map import chair_approach
        from core.classroom_spatial import shortest_approach
        for pose in (START, (0.0, 0.0), (-3.7, 0.08)):
            for chairs in (False, True):
                costs = {}
                for key, r in self.rects.items():
                    if key.startswith("chair_") and chairs:
                        path = chair_approach(self.grid, pose, r)
                    elif key[0].isdigit() and not chairs:
                        path = self.grid.route(pose, self.places[key].stand)
                    else:
                        continue
                    if path:
                        costs[key] = sum(math.dist(a, b) for a, b in zip([pose, *path], path))
                choice = shortest_approach(chairs, self.rects, pose)
                self.assertAlmostEqual(choice.distance, min(costs.values()))
                self.assertAlmostEqual(choice.distance, costs[choice.key])

    def test_temporary_blockage_changes_the_route_offer(self):
        from core.classroom_spatial import shortest_approach
        first = shortest_approach(False, self.rects, START)
        blocked = Rect(*self.places[first.key].stand, .05, .05)
        second = shortest_approach(False, self.rects, START, obstacles=[blocked])
        self.assertIsNotNone(second)
        self.assertNotEqual(first.key, second.key)
        self.assertIsNone(shortest_approach(False, self.rects, (math.nan, 0)))

    def test_partial_or_degenerate_furniture_cannot_create_a_false_gap(self):
        world = world_nodes()
        nodes = {key: world[name] for key, (name, _, _) in FURNITURE.items()}
        seat = nodes.pop("chair_1L_1")
        self.assertEqual(read_furniture(nodes), {})
        nodes["chair_1L_1"] = seat
        for bad in (None, [0] * 8, [0] * 9, [0, -1, 0, 0, -1, 0, 0, 0, 1], [None] * 9):
            seat.getOrientation.return_value = bad
            self.assertEqual(read_furniture(nodes), {})
        seat.getOrientation.return_value = (0, -1, 0, 1, 0, 0, 0, 0, 1)
        rotated = read_furniture(nodes)["chair_1L_1"]
        self.assertEqual((rotated.dx, rotated.dy), (.22, .25))

    def test_flexible_order_minimises_grid_distance_including_requested_return(self):
        keys = ("board", "back", "screen")
        origin = self.places["door"]

        def metres(order, returning):
            starts = [origin.stand] + [self.places[k].stand for k in order]
            if returning:
                starts.append(origin.stand)
            distance = 0
            for start, goal in zip(starts, starts[1:]):
                path = self.grid.route(start, goal)
                self.assertTrue(path)
                distance += sum(math.dist(a, b) for a, b in zip([start, *path], path))
            return distance

        for returning in (False, True):
            suffix = ("return_origin",) if returning else ()
            steps = tuple("go_" + k for k in keys) + suffix
            chosen = best_order(steps, self.rects, origin.stand, origin)
            order = [s[3:] for s in chosen if s.startswith("go_")]
            self.assertCountEqual(order, keys)
            self.assertEqual(chosen[len(keys):], suffix)
            self.assertAlmostEqual(metres(order, returning),
                                   min(metres(p, returning) for p in permutations(keys)))

    def test_registered_destinations_connected(self):
        self.assertEqual(set(self.places), set(LABELS))
        self.assertEqual(len(self.places), 17)
        for key, place in self.places.items():
            with self.subTest(target=key):
                route = self.grid.route(START, place.stand)
                self.assertTrue(route)
                self.assertEqual(route[-1], place.stand)
                for a, b in zip([START] + route, route):
                    self.assertTrue(self.grid.clear(a, b, 0.32))

    def test_aisle_detour_and_sealed_route(self):
        end = self.places["back"].stand
        self.assertEqual(self.grid.route(START, end), [end])
        obstacle = Rect(-1.28, -0.34, 0.175, 0.24)
        grid = Grid([*self.rects.values(), obstacle])
        route = grid.route(START, end)
        self.assertGreater(len(route), 1)
        for a, b in zip([START] + route, route):
            self.assertTrue(grid.clear(a, b))
        self.assertFalse(Grid([Rect(-1, 0, 0.2, 4)]).route(START, end))
        self.assertFalse(grid.route(START, (math.nan, 0)))

    def test_lidar_rejects_speckle_and_recognises_obstruction(self):
        scan = [math.inf] * 181
        scan[93] = 0.873
        self.assertFalse(scan_obstacles(scan, (0, 0), 0, 2, []))
        scan[89:92] = [1.0, 1.0, 1.0]
        hits = scan_obstacles(scan, (0, 0), math.pi / 2, 2, [])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].y, 1.2)
        self.assertFalse(scan_obstacles(scan, (0, 0), math.pi / 2, 2, hits))

    def test_turn_in_place_and_yaw_wrap(self):
        left, right, _ = steering((0, 0), 0, (-1, 0))
        self.assertEqual(left + right, 0)
        self.assertLess(abs(steering((0, 0), -math.pi + 0.01, (-1, 0.01))[2]), 0.03)


def proposal(*steps):
    return json.dumps({"steps": steps, "emotion": "happy", "response": "OK"})


class PlanningTests(unittest.TestCase):
    @patch("core.classroom_plan.request_structured")
    def test_inspection_only_allows_verified_action_types(self, model):
        model.return_value = json.dumps(dict(target="shelf", intent="inspect_and_return"))
        request = "Please go to the books and inspect then come back"
        plan = infer_plan(request, (), "")
        self.assertTrue(plan.confirm)
        self.assertEqual(plan.steps, ("go_shelf", "observe", "return_origin", "report_observation"))
        for phrase in ("Go to the board and inspect then return",
                       "Go to the shelf or board, inspect and return",
                       "Go to the books but never look and come back",
                       "Go to the bookcase, inspect and return to the door",
                       "Go to the second desk, inspect it and return"):
            self.assertFalse(infer_plan(phrase, (), "").steps)
        model.return_value = json.dumps(dict(target="origin", intent="inspect_and_return"))
        self.assertFalse(infer_plan(request, (), "").steps)
        model.return_value = json.dumps(dict(target="shelf", intent="other"))
        self.assertFalse(infer_plan(request, (), "").steps)
        model.return_value = json.dumps(dict(target="board", intent="inspect_and_return", x=3))
        with self.assertRaises(DialogueError):
            infer_plan(request, (), "")

    def test_order_and_context(self):
        self.assertEqual(
            direct_plan("Could you go to the second desk by the window and then nod?").steps,
            ("go_2R", "nod"),
        )
        self.assertEqual(
            direct_plan("go to the opposite desk and wave", "2R").steps, ("go_2L", "wave")
        )
        self.assertEqual(direct_plan("go to the next row", "2R").steps, ("go_3R",))
        self.assertIsNone(destination("next row", "4R"))
        self.assertEqual(
            direct_plan("go to the screen and tell me what is on it").steps,
            ("go_screen", "inspect"),
        )
        self.assertEqual(direct_plan("go to the door then face it").steps, ("go_door", "face_door"))

    def test_rejects_ambiguous_or_unrelated_desks(self):
        for phrase in (
            "the second floor by the window",
            "the first or second desk by the window",
            "second door window",
            "second desk",
            "first fourth desk by the window",
        ):
            self.assertIsNone(destination(phrase))
        self.assertIsNone(direct_plan("Go to the door and fly away"))
        self.assertIsNone(direct_plan("Go to the door or the windows"))

    def test_independent_authorisation(self):
        for phrase in (
            "Do not go to the door",
            "How can I get to the door?",
            "If you go to the door",
            "Repeat go to the door",
            "Is the door open?",
            "Go to the door or board",
        ):
            self.assertFalse(validated_proposal(phrase, proposal("go_door")).steps)
            self.assertIsNone(direct_plan(phrase))
        for raw in (
            "{}",
            proposal("go_unknown"),
            proposal(*["wave"] * 6),
            proposal({}),
            "not json",
        ):
            with self.assertRaises(DialogueError):
                validated_proposal("Go to the exit", raw)

    @patch("core.classroom_plan.request_structured", return_value=proposal("go_screen"))
    def test_free_form_travel_requires_confirmation_and_preserves_gesture(self, model):
        p = infer_plan("Take me to where the slides are shown and wave", [], "floor")
        self.assertEqual(p.steps, ("go_screen", "wave"))
        self.assertTrue(p.confirm)
        self.assertEqual(model.call_count, 1)

    def test_indirect_travel_needs_confirmation_and_respects_negation(self):
        raw = proposal("go_screen")
        text = "I need a better view of the slides. Could you take me closer?"
        self.assertTrue(validated_proposal(text, raw).confirm)
        for prefix in ("If I said ", "Please repeat ", "Don't "):
            self.assertFalse(validated_proposal(prefix + text, raw).steps)

    def test_voice_interruptions(self):
        for phrase in ("Stop and turn around", "No, stop there", "stop right now"):
            self.assertEqual(parse_spoken_command(phrase).action, "stop")
        self.assertFalse(
            should_suppress_during_robot_speech(
                "hold on", True, 0.2, last_utterance="Heading to the board."
            )
        )
        self.assertTrue(
            should_suppress_during_robot_speech(
                "hold on", True, 0.2, last_utterance="Hold on please."
            )
        )

    def test_corrupt_heading_triggers_same_frame_retry(self):
        self.assertIsNone(heading_from_lines("21 ( ?ircular orbits"))
        job = Request(3, "Read the slide", (), "", (2, 2, bytes(16)), slide=True)
        with patch("core.classroom.read_heading", side_effect=[None, "Clear heading"]) as ocr:
            self.assertEqual(job.run().heading, "Clear heading")
            self.assertEqual(ocr.call_count, 2)
            self.assertNotEqual(ocr.call_args_list[0], ocr.call_args_list[1])

    @patch("core.classroom.read_heading")
    def test_inspection_requires_independent_lettering_evidence(self, read):
        guess = 'Books with titles like "Campus Library".'
        read.return_value = "CAMPUS LIBRARY"
        self.assertEqual(inspection_caption(guess, b"png"), "In the image I can read CAMPUS LIBRARY")
        read.assert_called_once_with(b"png")
        for line in ("LIB", None, "EXIT"):
            read.return_value = line
            self.assertIn("couldn't verify", inspection_caption(guess, b"png"))
        read.reset_mock()
        self.assertEqual(inspection_caption("Wooden shelves.", b"png"), "Wooden shelves.")
        read.assert_not_called()

    def test_inspection_caption_does_not_assert_unverified_counts(self):
        self.assertEqual(
            qualitative_caption('A red case has four shelves with books and a sign reading "TELEPHONE".'),
            'A red case has shelves with books and a sign reading "TELEPHONE".',
        )
        self.assertEqual(qualitative_caption("5 books are visible."), "Books are visible.")
        self.assertIn("couldn't verify", qualitative_caption("I counted four."))
        self.assertEqual(qualitative_caption("An empty whiteboard."), "An empty whiteboard.")

    def test_inspection_crop_clamps_to_the_edges_and_preserves_pixels(self):
        pixels = bytes(range(200)) * 512
        frame = (160, 160, pixels)
        w, h, image = crop_camera_frame(frame, (8, 8, 24, 26))
        self.assertEqual((w, h, len(image)), (32, 33, 32 * 33 * 4))
        self.assertEqual(image[:128], pixels[:128])
        self.assertEqual(image[128:256], pixels[640:768])
        self.assertEqual(crop_camera_frame(frame, (20, 20, 1, 1)), frame)

    def test_camera_and_heading(self):
        self.assertTrue(encode_camera(1, 1, bytes([40, 30, 20, 255])).startswith(b"\x89PNG"))
        with self.assertRaises(DialogueError):
            encode_camera(2, 2, b"bad")
        self.assertEqual(
            heading_from_lines("8 noise\n12 Oscillations\n11 Exercise"), "Oscillations"
        )
        self.assertIsNone(heading_from_lines("20 @@@@@@@\n6 tiny\n12 aaaaaaa"))

    @patch("core.classroom.read_heading", return_value="Momentum")
    @patch("core.classroom.generate_local_vision_summary")
    def test_heading_from_frame_precedes_slow_model(self, vision, heading):
        answer = Request(2, "Read the slide", (), "", (1, 1, bytes(4))).run()
        self.assertIn("Momentum", answer.response)
        vision.assert_not_called()


class TaskTests(unittest.TestCase):
    def setUp(self):
        c = self.c = MagicMock()
        c.robot.getFromDef.side_effect = world_nodes().__getitem__
        c.robot.getTime.return_value = 1
        c.mode, c.emergency_stop, c.action, c.camera_view = "floor", False, None, "robot"
        c.dialogue_epoch, c.dialogue_history, c.dialogue_requests = 1, [], Queue()
        c.gps.getValues.return_value = (*START, 0)
        c.imu.getRollPitchYaw.return_value = (0, 0, 0)
        c.range_safety = RangeSafetyMonitor()
        c.range_fault_injected = False
        c.range_sensor.getValue.return_value = 1.5
        c.robot.getDevice.return_value.getRangeImage.return_value = [math.inf] * 181
        self.room = Classroom(c)

    def test_polite_single_gesture_takes_the_exact_route_without_language_inference(self):
        for words, expected in (("wave with your right hand", "wave_right"),
                                ("could you wave with your left hand please", "wave_left"),
                                ("turn your head to the left", "look_left")):
            with self.subTest(words=words), patch.object(self.room, "accept") as accept:
                self.room.handle(words, semantic=True)
                self.assertEqual(accept.call_args.args[0].steps, (expected,))
                self.assertFalse(accept.call_args.args[0].confirm)
                self.assertTrue(self.c.dialogue_requests.empty())

    def test_disputed_and_quoted_gestures_do_not_get_an_immediate_motor_command(self):
        for words, alternative in (("wave with your right hand", "wave with your left hand"),
                                   ('say "wave with your left hand"', ""),
                                   ("please do not wave with your right hand", "")):
            with self.subTest(words=words), patch.object(self.room, "accept") as accept:
                self.room.handle(words, alternative=alternative, semantic=True)
                accept.assert_not_called()

    def test_distance_questions_keep_both_choices_and_distinguish_travel(self):
        r, c = self.room, self.c
        r.handle("Between the bookshelf and the board, which is closer?", semantic=True)
        self.assertEqual(r.mentioned, "board")
        self.assertIn("3.56 metres", c.say.call_args.args[0])
        r.handle("What about from the door?")
        self.assertEqual(r.mentioned, "shelf")
        self.assertIn("from the door", c.say.call_args.args[0])
        r.handle("Which one is farther?")
        self.assertEqual(r.mentioned, "board")
        self.assertEqual(r.comparison.question.reference, "door")
        r.handle("Which is a shorter drive?")
        self.assertEqual(r.mentioned, "board")
        self.assertIn("2.43 metres", c.say.call_args.args[0])
        r.handle("How much closer?")
        self.assertIn("4.84 metres", c.say.call_args.args[0])
        self.assertFalse(r.drive.key or r.proposed)
        self.assertTrue(c.dialogue_requests.empty())
        r.handle("Face the other one and nod", semantic=True)
        self.assertEqual(r.proposed, ("face_shelf", "nod"))
        original = (r.proposed, r.expires)
        c.robot.getTime.return_value += 3.0
        r.handle("Why did you choose that?")
        self.assertIn("longer", c.say.call_args.args[0])
        self.assertEqual((r.proposed, r.expires), original)
        r.handle("yes")
        self.assertTrue(r.drive.face_only)
        self.assertEqual((r.drive.key, r.queue), ("shelf", ["nod"]))
        r.handle("Why are you heading there?")
        self.assertIn("face the red bookshelf", c.say.call_args.args[0])
        self.assertEqual((r.drive.key, r.queue), ("shelf", ["nod"]))

    def test_ranked_goal_moving_before_yes_needs_a_new_yes(self):
        r, c = self.room, self.c
        r.handle("Is the board or the bookshelf closer?")
        r.handle("Go to the closer one and wave", semantic=True)
        self.assertEqual(r.proposed, ("go_board", "wave"))
        c.gps.getValues.return_value = (-3.3, -2.5, 0)
        r.handle("yes")
        self.assertEqual(r.proposed, ("go_shelf", "wave"))
        self.assertIn("changed", c.say.call_args.args[0])
        self.assertFalse(r.drive.key or r.current)
        r.handle("no")
        r.handle("yes")
        self.assertFalse(r.drive.key or r.proposed)

    def test_comparison_during_a_trip_cannot_replace_it_or_consume_a_map_update(self):
        r, c = self.room, self.c
        r.handle("go to the board and wave")
        before = r.drive.rects.copy()
        r.drive.nodes["shelf"].getPosition.return_value = (-3.0, -2.0, 0)
        r.handle("Which is closer to the shelf, the door or the windows?")
        self.assertEqual(r.mentioned, "door")
        self.assertEqual(r.drive.rects, before)
        self.assertEqual((r.drive.key, r.queue), ("board", ["wave"]))
        r.handle("I have changed my mind, remain right where you are.")
        self.assertFalse(r.current or r.queue or r.saved)

    def test_expired_comparison_or_missing_map_cannot_fall_back_to_a_previous_goal(self):
        r, c = self.room, self.c
        r.last_place = "door"
        r.handle("Which is nearer, the board or the bookshelf?")
        c.robot.getTime.return_value = 94.0
        r.handle("go there")
        self.assertFalse(r.proposed or r.drive.key)
        self.assertIn("clear selection", c.say.call_args.args[0])
        r.drive.nodes["board"].getPosition.return_value = (math.nan, 1, 0)
        r.handle("Which is nearer, the board or the bookshelf?")
        self.assertIn("couldn't verify", c.say.call_args.args[0])
        r.handle("Face the closer one")
        self.assertFalse(r.proposed or r.drive.key)

    def test_comparisons_refuse_ties_and_do_not_reinterpret_unrelated_questions(self):
        from core.classroom_reasoning import Comparison, Evidence, comparison_question, decision_question
        q = Comparison(("shelf", "board"))
        tied = Evidence(q, 3.00, 3.03)
        self.assertIsNone(tied.selected)
        self.assertIn("both", tied.explain())
        self.assertIsNone(comparison_question("which planet has a longer route", q))
        self.assertIsNone(comparison_question("which desk is closest to the presentation screen", q))
        self.assertFalse(decision_question("why is that planet going around the sun"))
        self.assertIsNone(comparison_question("don't go to the closer one", q))
        self.assertIsNone(comparison_question("which is closer the board or the shelf then go", q))

    def test_relative_positions_compare_with_landmark_not_robot_or_parking_point(self):
        r, c = self.room, self.c
        r.handle("Which seat is closest to the door?", semantic=True)
        self.assertEqual(r.mentioned, "chair_1L_1")
        self.assertIn("2.0 metres from the door", c.say.call_args.args[0])
        self.assertIn("2.4 metres from me", c.say.call_args.args[0])
        r.handle("How about the one nearest to the blackboard?")
        self.assertEqual(r.mentioned, "chair_1R_2")
        r.handle("Which student desk is farthest from the teacher's desk?")
        self.assertEqual(r.mentioned, "4R")
        r.handle("Which chair is closest to it?")
        self.assertEqual(r.mentioned, "chair_4R_2")
        self.assertFalse(r.drive.key or r.proposed or r.current)
        self.assertTrue(c.dialogue_requests.empty())
        r.handle("Face it", semantic=True)
        self.assertEqual(r.drive.key, "chair_4R_2")
        self.assertTrue(r.drive.face_only)

    def test_relative_seat_requires_consent_to_a_reachable_alternative(self):
        r, c = self.room, self.c
        r.handle("Take me to the chair nearest to the door and nod", semantic=True)
        self.assertIn("can't reach", c.say.call_args.args[0])
        self.assertIn("instead", c.say.call_args.args[0])
        self.assertEqual(r.proposed, ("go_chair_1L_2", "nod"))
        self.assertFalse(r.drive.key or r.queue)
        r.handle("No")
        r.handle("Yes")
        self.assertFalse(r.proposed or r.drive.key or r.queue)

    def test_recheck_ranking_before_confirmation_and_track_id_after(self):
        r, c = self.room, self.c
        r.handle("Please turn towards the seat closest to the bookshelf.")
        self.assertEqual(r.proposed, ("face_chair_4L_1",))
        r.drive.nodes["chair_2R_1"].getPosition.return_value = (-4.0, -2.0, 0)
        r.handle("yes")
        self.assertIn("changed", c.say.call_args.args[0])
        self.assertEqual(r.proposed, ("face_chair_2R_1",))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertTrue(r.drive.face_only)
        self.assertEqual(r.drive.key, "chair_2R_1")

    def test_mixed_trip_discloses_the_alternative_before_go_home(self):
        r = self.room
        r.handle("Go to the seat closest to the door and then drive home", semantic=True)
        self.assertEqual(r.proposed, ("go_chair_1L_2", "go_home"))
        self.assertIn("can't reach", self.c.say.call_args.args[0])
        self.assertIn("starting point", self.c.say.call_args.args[0])
        self.assertFalse(r.current or r.drive.key)
        r.handle("no")
        r.handle("yes")
        self.assertFalse(r.current or r.queue or r.drive.key)

    def test_mixed_tour_binds_pronoun_and_rechecks_both_visits_before_departure(self):
        r = self.room
        r.handle("Visit the student desk nearest the door, then the chair closest to it and wave")
        self.assertEqual(r.proposed, ("go_1L", "go_chair_1L_2", "wave"))
        r.drive.nodes["1L"].getPosition.return_value = (-3.7, -2.0, 0)
        r.handle("yes")
        self.assertFalse(r.drive.key)
        self.assertIn("changed", self.c.say.call_args.args[0])
        self.assertEqual(r.proposed[0], "go_2L")
        self.assertEqual(r.proposed[1], "go_chair_2L_2")
        r.handle("yes")
        self.assertEqual(r.drive.key, "2L")
        self.assertFalse(r.tour.references)
        r.handle("pause")
        r.drive.nodes["1L"].getPosition.return_value = (.65, -1.72, 0)
        r.handle("resume")
        self.assertEqual(r.drive.key, "2L")
        self.assertEqual(r.queue, ["go_chair_2L_2", "wave"])

    def test_flexible_seat_tour_uses_reachable_approaches_and_keeps_gestures(self):
        r = self.room
        r.handle("Visit the chair nearest the bookshelf and the chair nearest the screen "
                 "in any order and nod at each stop then come back")
        self.assertEqual(r.proposed, ("go_chair_4L_1", "nod", "go_chair_1L_2", "nod", "return_origin"))
        r.handle("yes")
        self.assertIn(r.drive.key, {"chair_1L_2", "chair_4L_1"})
        remaining = "chair_1L_2" if r.drive.key == "chair_4L_1" else "chair_4L_1"
        self.assertTrue(r.drive.route)
        self.assertEqual(r.queue, ["nod", "go_" + remaining, "nod", "return_origin"])
        r.handle("skip this stop")
        self.assertEqual(r.drive.key, remaining)
        self.assertEqual(r.queue, ["nod", "return_origin"])

    def test_indirect_tour_is_atomic_and_stale_model_result_is_discarded(self):
        r, c = self.room, self.c
        prompt = "Visit the door then the chair closest to where books are kept and nod"
        r.handle(prompt, semantic=True)
        job = c.dialogue_requests.get_nowait()
        self.assertFalse(r.proposed or r.drive.key)
        with patch("core.classroom_spatial.request_structured", return_value='{"noun":"sink"}'):
            r.receive(job, job.run())
        self.assertFalse(r.proposed or r.drive.key)
        with patch("core.classroom_spatial.request_structured", return_value='{"noun":"bookshelf"}'):
            result = job.run()
        c.dialogue_epoch += 1
        r.receive(job, result)
        self.assertFalse(r.proposed or r.drive.key)
        r.handle(prompt, semantic=True)
        job = c.dialogue_requests.get_nowait()
        r.receive(job, result)
        self.assertEqual(r.proposed, ("go_door", "go_chair_4L_1", "nod"))
        r.handle("Actually, go to the screen instead", semantic=True)
        self.assertEqual(r.proposed, ("go_screen",))
        self.assertFalse(r.drive.key or r.saved)

    def test_long_relative_confirmation_and_spoken_replacement(self):
        r, c = self.room, self.c
        r.handle("Visit the seat nearest the shelf and the seat closest to the screen "
                 "and the chair farthest from the door and the chair nearest the windows "
                 "in any order and come back")
        self.assertGreater(r.expires, 22)
        c.robot.getTime.return_value = 22
        r.handle("yes")
        self.assertTrue(r.drive.key.startswith("chair_"))
        pose = r.drive.places[r.drive.key]
        r.drive.nodes["chair_2R_2"].getPosition.return_value = (-1.4, 2.5, 0)
        c.robot.getTime.return_value += .3
        r.update()
        self.assertEqual(r.drive.replans, 0)
        self.assertEqual(r.drive.places[r.drive.key], pose)
        r.handle("Go to the student desk nearest the door instead", semantic=True)
        self.assertEqual(r.proposed, ("go_1L",))
        self.assertFalse(r.saved or r.queue or r.current)
        r.handle("no")
        r.handle("resume")
        self.assertFalse(r.drive.key)

    def test_relative_selection_cannot_silently_drop_constraints(self):
        r = self.room
        for phrase in (
            "Go to the seat closest to the door or the screen",
            "Go to the seat closest to the door and then fly home",
            "Do not move to the closest student desk to the board",
            "If I asked you to go to the nearest chair to the bookshelf would you?",
            "Go to the closest empty seat to the board",
            "Go to the chair closest to the piano",
            "Go to the chair closest to the desk",
            "Go to the chair closest to where students sit",
            "Go to the one nearest to the window",
            "Go to the chair closest to the door and don't wave",
        ):
            with self.subTest(phrase=phrase):
                r.handle(phrase, semantic=True)
                self.assertFalse(r.proposed or r.current or r.drive.key or r.queue)
                self.assertTrue(self.c.dialogue_requests.empty())

    def test_relative_replacement_drops_withdrawn_task_and_keeps_tail(self):
        r = self.room
        r.handle("Go to the screen")
        r.handle("Forget the screen. Park by the closest chair to the bookshelf and wave.")
        self.assertFalse(r.drive.key or r.saved)
        self.assertEqual(r.proposed, ("go_chair_4L_1", "wave"))
        r.handle("yes")
        self.assertEqual(r.drive.key, "chair_4L_1")
        self.assertEqual(r.queue, ["wave"])
        r.handle("Which desk is closest to the presentation screen?")
        self.assertIn("One match", self.c.say.call_args.args[0])
        self.assertEqual(r.drive.key, "chair_4L_1")
        self.assertEqual(r.queue, ["wave"])

    def test_indirect_landmark_uses_live_geometry_and_validated_model_output(self):
        r, c = self.room, self.c
        phrase = "Face the chair closest to where the books are kept"
        for raw in ("garbage", '{"noun":"chair_2L_1"}', '{"noun":"bookshelf","steps":["go_home"]}',
                    '{"noun":"unknown"}', '{"noun":[]}', '{"noun":"door"}', '{"noun":"sink"}'):
            r.handle(phrase, semantic=True)
            job = c.dialogue_requests.get_nowait()
            with patch("core.classroom_spatial.request_structured", return_value=raw):
                r.receive(job, job.run())
            self.assertFalse(r.drive.key or r.proposed)
        r.handle(phrase, semantic=True)
        job = c.dialogue_requests.get_nowait()
        with patch("core.classroom_spatial.request_structured", return_value='{"noun":"bookshelf"}'):
            result = job.run()
        c.dialogue_epoch += 1
        r.receive(job, result)
        self.assertFalse(r.proposed)
        r.handle(phrase, semantic=True)
        job = c.dialogue_requests.get_nowait()
        r.drive.nodes["shelf"].getPosition.return_value = (0.1, 3.1, 0)
        r.receive(job, result)
        self.assertEqual(r.proposed, ("face_chair_1R_2",))
        self.assertFalse(r.drive.key)

    def test_elliptical_correction_preserves_verb_and_requires_fresh_confirmation(self):
        r = self.room
        r.handle("Go to the student desk closest to the door")
        self.assertEqual(r.proposed, ("go_1L",))
        r.handle("Actually the one nearest the blackboard")
        self.assertEqual(r.proposed, ("go_1R",))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertEqual(r.drive.key, "1R")
        r.handle("Actually the one nearest the door instead")
        self.assertFalse(r.drive.key or r.saved)
        self.assertEqual(r.proposed, ("go_1L",))
        r.handle("Actually which seat is nearest the door?")
        self.assertEqual(r.mentioned, "chair_1L_1")
        self.assertFalse(r.proposed or r.drive.key)

    def test_generic_desk_inference_does_not_assume_a_lecturer(self):
        r, c = self.room, self.c
        with patch("core.classroom_spatial.request_structured", return_value='{"noun":"desk"}'):
            r.handle("Face the seat closest to where people take notes")
            job = c.dialogue_requests.get_nowait()
            r.receive(job, job.run())
            self.assertFalse(r.drive.key or r.proposed)
            r.handle("Face the seat closest to where the lecturer takes notes")
            job = c.dialogue_requests.get_nowait()
            r.receive(job, job.run())
            self.assertEqual(r.proposed, ("face_chair_1L_1",))

    def test_relative_mode_expiry_and_invalid_map(self):
        r, c = self.room, self.c
        phrase = "Approach the chair nearest to the red bookshelf"
        c.mode = "tabletop"
        r.handle(phrase)
        self.assertFalse(r.proposed or r.drive.key)
        c.mode = "floor"
        r.handle(phrase)
        c.robot.getTime.return_value = 25
        r.handle("yes")
        self.assertFalse(r.proposed or r.drive.key)
        r.handle(phrase)
        r.drive.nodes["chair_3L_1"].getPosition.return_value = (math.nan, 1, 0)
        r.handle("yes")
        self.assertFalse(r.proposed or r.drive.key)

    def test_dialogue_window_is_bounded_and_recall_does_not_reenter_history(self):
        r, c = self.room, self.c
        for i in range(22):
            r.receive(Request(1, f"My project number is {i}", (), ""), Plan(response="All right."))
        self.assertEqual(len(c.dialogue_history), 40)
        self.assertEqual(c.dialogue_history[0], ("user", "My project number is 2"))
        before = list(c.dialogue_history)
        r.handle("What did I say about my project?", semantic=True)
        job = c.dialogue_requests.get_nowait()
        r.receive(job, job.run())
        self.assertEqual(c.dialogue_history, before)
        self.assertIn("number is 21", c.say.call_args.args[0])
        self.assertEqual(r.recent_exchanges, before)

    def test_lesson_recall_is_read_only_and_never_added_to_planning_history(self):
        r, c = self.room, self.c
        c.describe_scene.return_value = "floor"
        r.topic, r.topic_until = "Physics", 80
        r.receive(Request(1, "Why are tides periodic?", (), "", explain=r.topic),
                  Plan(response="The Moon influences tides."))
        r.handle("What did you say about tides?", semantic=True)
        job = c.dialogue_requests.get_nowait()
        result = job.run()
        self.assertIn("Moon influences tides", result.response)
        self.assertFalse(result.steps or c.dialogue_history)
        self.assertEqual(len(r.recent_exchanges), 2)

    def propose_lesson(self):
        r, c = self.room, self.c
        r.handle("Go to the bookshelf")
        self.assertEqual(r.drive.key, "shelf")
        r.handle("Actually, forget about the bookshelf. Read the slide and explain it when you come back.",
                 semantic=True)
        self.assertFalse(r.drive.key or r.saved)
        job = c.dialogue_requests.get_nowait()
        self.assertNotIn("bookshelf", job.text)
        with patch("core.classroom_plan.request_structured", return_value='{"intent":"read_explain_and_return"}'):
            r.receive(job, job.run())
        self.assertEqual(r.proposed, ("go_screen", "inspect_slide", "return_origin", "discuss_topic"))
        self.assertFalse(r.drive.key or r.saved)

    def test_decline_replacement_does_not_revive_cancelled_trip(self):
        self.propose_lesson()
        self.room.handle("No")
        self.room.handle("Resume")
        self.assertFalse(self.room.drive.key or self.room.queue or self.room.proposed)

    def test_pause_retains_confirmed_departure(self):
        self.propose_lesson()
        r, c = self.room, self.c
        c.gps.getValues.return_value = (1.25, -.02, 0)
        r.handle("Yes")
        c.gps.getValues.return_value = (1.8, 0, 0)
        r.handle("Pause")
        self.assertIsNone(r.drive.key)
        r.lesson_origin = None
        r.handle("Resume")
        self.assertEqual(r.drive.key, "screen")
        self.assertEqual(r.lesson_origin.stand, (1.25, -.02))

    def capture_lesson(self):
        self.propose_lesson()
        r, c = self.room, self.c
        r.topic, r.topic_until = "Previous slide", 0
        r.handle("Yes")
        self.assertFalse(r.topic)
        c.gps.getValues.return_value = (*r.drive.places["screen"].stand, 0)
        with patch.object(r.drive, "step", return_value="arrived"):
            r.update()
        c.robot.getTime.return_value = 2
        r.update()
        self.assertEqual(r.current, "inspect_slide")
        c.robot.getTime.return_value = 4
        c.last_speaker_playback_state = False
        c.latest_recognition = {"scene-screen": (3, 3)}
        c.last_recognition_time = 4
        c.recognition_frame = (32, 32, bytes(32 * 32 * 4))
        c.recognition_boxes = {"scene-screen": (16, 16, 20, 20)}
        c.camera.getWidth.return_value = c.camera.getHeight.return_value = 1
        c.camera.getImage.return_value = bytes(4)
        r.update()
        self.assertEqual(r.queue, ["return_origin", "discuss_topic"])
        return c.dialogue_requests.get_nowait()

    def test_no_expiry_check_before_capture_or_premature_explanation(self):
        job = self.capture_lesson()
        r, c = self.room, self.c
        c.say.reset_mock()
        r.receive(job, Plan(heading="Gravitation", response="Would you like an explanation?"))
        c.say.assert_not_called()
        c.robot.getTime.return_value = 6
        r.update()
        self.assertEqual(r.drive.key, "origin")
        self.assertEqual(r.drive.departure.stand, START)
        self.assertEqual(r.queue, ["discuss_topic"])

    def test_unreadable_slide_invalidates_whole_itinerary(self):
        job = self.capture_lesson()
        r, c = self.room, self.c
        r.receive(job, Plan(response="Unreadable"))
        c.robot.getTime.return_value = 6
        r.update()
        self.assertFalse(r.queue or r.drive.key or r.lesson_origin or r.topic)
        c.recover.assert_called_once()

    def test_settled_heading_does_not_mask_a_missed_parking_point(self):
        c, drive = self.c, self.room.drive
        self.assertTrue(drive.start(c, "door"))
        drive.route.clear()
        place = drive.places["door"]
        xy = (place.stand[0] - .25, place.stand[1])
        c.gps.getValues.return_value = (*xy, 0)
        c.imu.getRollPitchYaw.return_value = (0, 0, math.atan2(place.face[1] - xy[1], place.face[0] - xy[0]))
        for _ in range(4):
            self.assertEqual(drive.step(c), "running")
        self.assertEqual(drive.replans, 1)
        self.assertTrue(drive.route)
        self.assertFalse(any(call.args[1] == "pose_verified" for call in c.log.call_args_list))

    def test_face_only_verifies_the_target_on_the_final_settling_tick(self):
        c, drive = self.c, self.room.drive
        self.assertTrue(drive.start(c, "board", face_only=True))
        x, y = drive.places["board"].face
        c.imu.getRollPitchYaw.return_value = (0, 0, math.atan2(y - START[1], x - START[0]))
        for _ in range(3):
            self.assertEqual(drive.step(c), "running")
        node = drive.nodes["board"]
        node.getPosition.return_value = (x, y + .4, 0)
        self.assertEqual(drive.step(c), "running")
        self.assertEqual(drive.replans, 1)
        self.assertFalse(drive.route)
        x, y = drive.places["board"].face
        c.imu.getRollPitchYaw.return_value = (0, 0, math.atan2(y - START[1], x - START[0]))
        for _ in range(3):
            self.assertEqual(drive.step(c), "running")
        self.assertEqual(drive.step(c), "arrived")
        self.assertIsNone(c.log.call_args.kwargs["position_error_m"])

    def test_near_miss_aligns_with_saved_heading_without_orbiting(self):
        r, c = self.room, self.c
        place = Place((1.25, 0), (2.25, 0))
        self.assertTrue(r.drive.start(c, "origin", departure=place))
        r.drive.route = [place.stand]
        r.drive.straight_finish = True
        c.gps.getValues.return_value = (1.24, .04, 0)
        for _ in range(3):
            self.assertEqual(r.drive.step(c), "running")
            c.tracks.assert_called_with(0, 0)
        self.assertEqual(r.drive.step(c), "arrived")

    def test_replacement_ignores_a_late_slide_result(self):
        job = self.capture_lesson()
        r, c = self.room, self.c
        c.cancel_pending_dialogue.side_effect = lambda: setattr(c, "dialogue_epoch", c.dialogue_epoch + 1)
        r.handle("Forget the slide and go to the door")
        r.receive(job, Plan(heading="Old topic", response="Stale"))
        self.assertFalse(r.topic or r.drive.key or r.queue or r.saved)

    def test_oblique_departure_uses_shorter_clear_approach(self):
        r, c = self.room, self.c
        with patch("core.classroom_drive.Grid") as grid:
            grid.return_value.clear.side_effect = [False, True]
            grid.return_value.route.side_effect = lambda start, end: [end]
            place = Place((1.61, 0), (2.61, 0))
            self.assertTrue(r.drive.start(c, "origin", departure=place))
        self.assertTrue(r.drive.straight_finish)
        self.assertAlmostEqual(math.dist(*r.drive.route), .70)

    def propose_trip(self):
        r, c = self.room, self.c
        r.handle("Drive to the books and inspect then come back")
        job = c.dialogue_requests.get_nowait()
        with patch("core.classroom_plan.request_structured", return_value=json.dumps(
                dict(target="shelf", intent="inspect_and_return"))):
            r.receive(job, job.run())
        self.assertTrue(r.proposed)
        self.assertIsNone(r.drive.key)
        self.assertIsNone(r.inspection)

    def arrive_for_view(self):
        r, c = self.room, self.c
        self.propose_trip()
        c.gps.getValues.return_value = (-1.1, .05, 0)
        c.imu.getRollPitchYaw.return_value = (0, 0, 1.2)
        r.handle("yes")
        self.assertEqual(r.drive.key, "shelf")
        c.prepare_vision.assert_called_once_with()
        c.gps.getValues.return_value = (*r.drive.places["shelf"].stand, 0)
        with patch.object(r.drive, "step", return_value="arrived"):
            r.update()
        c.robot.getTime.return_value = 2
        r.update()
        self.assertEqual(r.current, "observe")
        c.robot.getTime.return_value = 3.4
        c.latest_recognition = {"scene-shelf": (3, 3)}
        c.last_recognition_time = 3
        c.recognition_frame = (32, 32, bytes(32 * 32 * 4))
        c.recognition_boxes = {"scene-shelf": (16, 16, 20, 20)}
        c.camera.getWidth.return_value = c.camera.getHeight.return_value = 1
        c.camera.getImage.return_value = bytes(4)

    def test_inspection_uses_confirmation_pose_and_delays_report(self):
        r, c = self.room, self.c
        self.arrive_for_view()
        r.update()
        job = c.dialogue_requests.get_nowait()
        description = "A red panel is visible."
        with patch("core.classroom.generate_local_vision_summary", return_value=description) as vision:
            r.receive(job, job.run())
        question = vision.call_args.args[1]
        self.assertNotIn("come back", question)
        self.assertIn("red bookshelf", question)
        self.assertIn("hidden surfaces", question)
        self.assertFalse(c.dialogue_history)
        self.assertNotIn(description, str(c.say.call_args_list))
        c.robot.getTime.return_value = 5
        r.update()
        self.assertEqual(r.drive.key, "origin")
        r.handle("pause")
        self.assertFalse(r.drive.key)
        c.gps.getValues.return_value = (-3.9, 0, 0)
        r.handle("resume")
        start = r.drive.places["origin"]
        self.assertEqual(start.stand, (-1.1, .05))
        self.assertAlmostEqual(start.face[1], .05 + math.sin(1.2))
        r.drive.rects = {}
        self.assertTrue(r.drive.refresh())
        self.assertEqual(r.drive.places["origin"], start)
        self.assertEqual(r.drive.reroute(c, (-3.9, 0)), "running")
        self.assertEqual(r.drive.route[-1], start.stand)
        with patch.object(r.drive, "step", return_value="arrived"):
            r.update()
        self.assertNotIn("origin", r.drive.places)
        c.robot.getTime.return_value = 6
        r.update()
        self.assertIn(description, c.say.call_args.args[0])
        self.assertIsNone(r.inspection)
        r.handle("what did you see there")
        self.assertIn("seconds ago", c.say.call_args.args[0])
        c.describe_scene.return_value = "test room"
        for q in ("Could you remind me of your findings on the last visit?",
                  "What did your camera pick up earlier?", "What did you find on the shelf last time?"):
            r.handle(q)
            self.assertIn(description, c.say.call_args.args[0])
            self.assertTrue(c.dialogue_requests.empty())
        r.handle("Summarise your latest discoveries")
        recall = c.dialogue_requests.get_nowait()
        self.assertIn("recall_observation", recall.state)
        self.assertNotIn(description, recall.state)
        self.assertNotIn(description, str(recall.history))
        r.receive(recall, validated_proposal(recall.text, proposal("recall_observation")))
        self.assertIn(description, c.say.call_args.args[0])
        self.assertFalse(r.drive.key)
        self.assertFalse(validated_proposal(recall.text, proposal("recall_observation", "go_door")).steps)
        c.robot.getTime.return_value = 190
        r.handle("what did you see there")
        self.assertNotIn(description, c.say.call_args.args[0])

    def test_new_obstacle_can_block_departure_and_does_not_trigger_report(self):
        r, c = self.room, self.c
        self.arrive_for_view()
        r.update()
        r.receive(c.dialogue_requests.get_nowait(), Plan(response="I saw a book."))
        node = r.drive.nodes["chair_1L_1"]
        node.getPosition.return_value = (*r.inspection.departure.stand, 0)
        c.robot.getTime.return_value = 5
        r.update()
        c.stop.assert_called_with("classroom_blocked", announce=False)
        self.assertFalse(r.drive.route)
        self.assertFalse(r.last_inspection)
        self.assertNotIn("I saw a book.", str(c.say.call_args_list))

    def remember(self, key, caption, now):
        rect = self.room.drive.rects[key]
        self.room.memory.record(Observation(key, now - 1, now, caption, (rect.x, rect.y)))
        self.c.robot.getTime.return_value = now

    def test_separate_views_in_spoken_order_and_context(self):
        r, c = self.room, self.c
        self.remember("shelf", "Books.", 3)
        self.remember("board", "Green surface.", 10)
        self.remember("screen", "A diagram.", 16)
        for query, expected in (
            ("What did you see at the bookshelf?", "Books."),
            ("What did you notice on the previous visit?", "Green surface."),
            ("What did you see on the first visit?", "Books."),
            ("What did you see there?", "A diagram."),
        ):
            r.handle(query)
            self.assertIn(expected, c.say.call_args.args[0])
        r.handle("Compare the screen and the red cabinet")
        answer = c.say.call_args.args[0]
        self.assertLess(answer.index("A diagram."), answer.index("Books."))
        self.assertNotIn("Green surface.", answer)
        self.assertEqual(r.mentioned, "shelf")
        self.assertFalse(r.drive.key)
        self.assertTrue(c.dialogue_requests.empty())
        self.assertFalse(c.dialogue_history)

    def test_follow_up_inspection_binds_only_the_recalled_target(self):
        r, c = self.room, self.c
        request = "Go there and look at it then come back"
        r.handle(request)
        self.assertTrue(c.dialogue_requests.empty())
        self.assertFalse(r.drive.key)
        self.remember("shelf", "Private caption.", 3)
        self.remember("screen", "A diagram.", 10)
        r.handle("What did you see at the bookshelf?")
        r.handle(request)
        job = c.dialogue_requests.get_nowait()
        self.assertIn("red bookshelf", job.text)
        self.assertNotIn("Private caption", job.text)
        with patch("core.classroom_plan.request_structured", return_value=json.dumps(
                dict(target="shelf", intent="inspect_and_return"))):
            r.receive(job, job.run())
        self.assertEqual(r.proposed[0], "go_shelf")
        self.assertIsNone(r.drive.key)
        r.handle("no")
        self.assertFalse(r.proposed)

    def test_expiry_revisit_and_moved_object(self):
        r, c = self.room, self.c
        self.remember("board", "First.", 2)
        self.remember("shelf", "Blue books.", 12)
        self.remember("board", "Second.", 60)
        self.assertEqual(len(r.memory.observations), 2)
        r.drive.rects["board"] = Rect(-2, -2, .25, .67)
        r.handle("What did you see on the whiteboard?")
        answer = c.say.call_args.args[0]
        self.assertIn("Second.", answer)
        self.assertNotIn("First.", answer)
        self.assertIn("position has since changed", answer)
        c.robot.getTime.return_value = 193
        for target in ("shelf", "lectern", "piano", "door", "student desk", "board and screen"):
            r.handle("What did you see at the " + target + "?")
            answer = c.say.call_args.args[0]
            self.assertNotIn("Second.", answer)
            self.assertNotIn("Blue books.", answer)
        self.assertEqual(list(r.memory.observations), ["board"])
        r.handle("What did you see on the board?")
        self.assertIn("Second.", c.say.call_args.args[0])
        r.memory.expire(0)
        self.assertFalse(r.memory.observations)

    def test_furniture_change_query_precedes_visual_recall(self):
        self.move_chair()
        self.room.handle("Did you notice any changes?")
        self.assertIn("moved", self.c.say.call_args.args[0])
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_inspection_decline_and_tabletop_lock(self):
        self.propose_trip()
        self.room.handle("no")
        self.assertFalse(self.room.proposed)
        self.assertFalse(self.room.drive.key)
        self.propose_trip()
        self.c.mode = "tabletop"
        self.room.handle("yes")
        self.assertFalse(self.room.drive.key)
        self.assertIn("locked", self.c.say.call_args.args[0])
        self.c.prepare_vision.assert_not_called()

    def test_missing_or_old_view_never_triggers_a_return(self):
        self.arrive_for_view()
        self.c.last_recognition_time = 1.99
        self.room.update()
        self.c.stop.assert_called_with("classroom_unseen", announce=False)
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_camera_reply_cannot_issue_a_command(self):
        r, c = self.room, self.c
        self.arrive_for_view()
        r.update()
        job = c.dialogue_requests.get_nowait()
        r.receive(job, Plan(("go_door",), "go now"))
        self.assertFalse(r.drive.key)
        c.stop.assert_called_with("classroom_vision", announce=False)
        c.dialogue_epoch += 1
        r.cancel()
        r.receive(job, Plan(response="Stale image."))
        self.assertFalse(r.queue)
        self.assertIsNone(r.last_inspection)

    def test_trip_confirmation_expires_and_invalid_pose_stops(self):
        self.propose_trip()
        self.c.robot.getTime.return_value = 22
        self.room.handle("yes")
        self.assertIsNone(self.room.drive.key)
        self.propose_trip()
        self.c.imu.getRollPitchYaw.return_value = (0, 0, math.nan)
        self.room.handle("yes")
        self.c.stop.assert_called_with("classroom_sensor_fault", announce=False)
        self.assertIsNone(self.room.drive.key)

    def test_select_place_without_desk_follow_up(self):
        for request, reply, key in (
            ("Go to the door or the windows", "The door", "door"),
            ("Go to the marker", "the screen", "screen"),
            ("Go over there", "windows", "windows"),
            ("Go to that one", "I meant the whiteboard", "board"),
        ):
            with self.subTest(request=request):
                self.room.cancel()
                self.room.handle(request)
                self.assertFalse(self.room.drive.key)
                self.assertTrue(self.room.clarify)
                self.room.handle(reply)
                self.assertEqual(self.room.drive.key, key)
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_follow_up_preserves_only_validated_gestures(self):
        r = self.room
        r.handle("Go to the door or the board and wave")
        r.handle("the board")
        self.assertEqual((r.drive.key, r.queue), ("board", ["wave"]))
        r.handle("Go to the marker and fly")
        r.handle("board")
        self.assertFalse(r.drive.key)

    def test_corrections_and_negative_cancel_motion(self):
        r = self.room
        r.handle("Go to the board")
        r.handle("No, go to the door")
        self.assertEqual(r.drive.key, "door")
        r.handle("Actually go to the screen and nod")
        self.assertEqual((r.drive.key, r.queue), ("screen", ["nod"]))
        r.handle("I meant the third desk by the window")
        self.assertEqual(r.drive.key, "3R")
        r.handle("Do not go to the desk")
        self.assertIsNone(r.drive.key)
        self.assertIsNone(r.saved)
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_cancel_expired_and_locked_clarification(self):
        for reason in ("cancel", "expiry", "tabletop"):
            self.room.handle("Go over there")
            if reason == "cancel":
                self.room.handle("no")
            elif reason == "expiry":
                self.c.robot.getTime.return_value += 21
            else:
                self.c.mode = "tabletop"
            self.room.handle("the door")
            self.assertFalse(self.room.drive.key)

    @patch.dict("os.environ", {"TULPAR_LLM_BACKEND": "ollama", "TULPAR_OLLAMA_MODEL": "qwen3:4b"})
    def test_local_identity_does_not_ask_model_to_guess(self):
        self.room.handle("Which model are you running?")
        self.assertIn("qwen3:4b", self.c.say.call_args.args[0])
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_distance_uses_remaining_route_and_keeps_queue(self):
        self.room.handle("Go to the door and wave")
        self.room.drive.route = [(1.0, 0.0), (1.0, 2.0)]
        self.c.gps.getValues.return_value = (0.0, 0.0, 0)
        self.room.handle("How much farther?")
        self.assertIn("3.0 metres", self.c.say.call_args.args[0])
        self.assertEqual(self.room.drive.key, "door")
        self.assertEqual(self.room.queue, ["wave"])

    def test_misheard_correction_does_not_continue_previous_drive(self):
        self.room.handle("Go to the door")
        self.room.handle("I meant that their desk by the window")
        self.assertFalse(self.room.drive.key)
        self.assertIn("Which row", self.c.say.call_args.args[0])
        self.room.handle("Third")
        self.assertEqual(self.room.drive.key, "3R")
        self.room.handle("pass")
        self.assertFalse(self.room.drive.key)
        self.room.handle("resume")
        self.assertEqual(self.room.drive.key, "3R")

    def test_multiturn_clarification(self):
        room = self.room
        room.handle("Go to a table")
        room.handle("The second one")
        self.assertFalse(room.drive.key)
        room.handle("Window side")
        self.assertEqual(room.drive.key, "2R")
        room.handle("Actually the other side")
        self.assertEqual(room.drive.key, "2L")

    def test_explicit_replacement_brakes_then_confirms_a_new_destination(self):
        r = self.room
        r.handle("Go to the screen")
        self.assertEqual(r.drive.key, "screen")
        r.handle("On second thought, could you go to the door rather than the screen?", semantic=True)
        self.assertIsNone(r.drive.key)
        self.assertEqual(r.proposed, ("go_door",))
        self.assertIsNone(r.saved)
        r.handle("No")
        r.handle("Resume")
        self.assertIsNone(r.drive.key)

    def test_hypothetical_replacement_cannot_redirect_a_route(self):
        r = self.room
        r.handle("Go to the screen")
        r.handle("If you go to the door instead of the screen what would happen?", semantic=True)
        self.assertEqual(r.drive.key, "screen")
        self.assertFalse(r.proposed)

    def test_polite_map_question_does_not_wait_for_the_model(self):
        self.room.handle("Could you tell me how many chairs are in this room?", semantic=True)
        self.assertIn("16 chairs", self.c.say.call_args.args[0])
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_question_grounded_in_pose_then_go_there(self):
        room = self.room
        room.handle("Where is the red bookshelf?")
        self.assertFalse(room.drive.key)
        self.assertIn("behind and to my right", self.c.say.call_args.args[0])
        room.handle("go there and wave")
        self.assertEqual(room.drive.key, "shelf")
        self.assertEqual(room.queue, ["wave"])

    def test_semantic_turn_preserves_referent_and_waits_for_permission(self):
        r = self.room
        self.c.describe_scene.return_value = "Floor mode."
        r.handle("Where is the bookshelf?")
        r.handle("How far away is it now?", semantic=True)
        self.assertIn("metres away", self.c.say.call_args.args[0])
        self.assertFalse(r.drive.key)
        r.handle("Can you make your way over there for me?", semantic=True)
        job = self.c.dialogue_requests.get_nowait()
        self.assertIn("Current referent: red bookshelf", job.state)
        r.mentioned = "door"  # Simulate a changed focus during inference.
        with patch("core.classroom_plan.request_structured", return_value=proposal("go_focus")):
            r.receive(job, job.run())
        self.assertEqual(r.proposed, ("go_shelf",))
        self.assertIsNone(r.drive.key)
        r.handle("yes")
        self.assertEqual(r.drive.key, "shelf")

    def test_model_outage_offers_complete_task_and_never_follows_a_quote(self):
        r = self.room
        for text, expected in (('"go to the screen"', ()),
                               ("go to the screen and wave", ("go_screen", "wave"))):
            r.handle(text, semantic=True)
            job = self.c.dialogue_requests.get_nowait()
            r.receive(job, None)
            self.assertEqual(r.proposed, expected)
            self.assertIsNone(r.drive.key)

    def test_rotating_the_robot_changes_the_answer(self):
        self.room.handle("How far is the screen from you?")
        self.assertIn("ahead", self.c.say.call_args.args[0])
        self.assertLess(abs(self.c.say.call_args.kwargs["referent_bearing"]), .32)
        self.c.imu.getRollPitchYaw.return_value = (0, 0, math.pi)
        self.room.handle("Where is the screen?")
        self.assertIn("behind", self.c.say.call_args.args[0])
        self.assertGreater(abs(self.c.say.call_args.kwargs["referent_bearing"]), 2.8)

    def move_chair(self, name="chair_1L_1", xy=(-1.3, -0.39), start=1):
        self.room.drive.nodes[name].getPosition.return_value = (*xy, 0)
        for dt in (0, 0.3, 0.6, 0.9):
            self.c.robot.getTime.return_value = start + dt
            self.room.update()

    def test_relocated_chair_replan_and_resume(self):
        room = self.room
        self.move_chair()
        room.handle("Did anybody rearrange the furniture?")
        self.assertIn("centre aisle", self.c.say.call_args.args[0])
        room.handle("Where is it?")
        self.assertIn("metres", self.c.say.call_args.args[0])
        room.handle("Go to it and wave")
        self.assertEqual(room.drive.key, "chair_1L_1")
        initial = room.drive.route[-1]
        self.move_chair(xy=(-1.84, 0.10), start=2.3)
        self.assertGreater(room.drive.replans, 0)
        self.assertNotEqual(room.drive.route[-1], initial)
        room.handle("pause")
        room.handle("resume")
        self.assertEqual(room.drive.places[room.drive.key].face, (-1.84, 0.1))
        self.assertEqual(room.queue, ["wave"])
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_moved_chair_without_evidence_and_occupancy(self):
        for question in ("Approach the chair that just moved", "Go to the nearest empty seat"):
            self.room.handle(question)
            self.assertIsNone(self.room.drive.key)
            self.assertFalse(self.room.proposed)
        self.assertTrue(self.c.dialogue_requests.empty())
        self.assertIn("occupied", self.c.say.call_args.args[0])

    def test_occupancy_takes_priority_over_distance_and_prevents_partial_visits(self):
        r, c = self.room, self.c
        for question in ("Go to the nearest empty seat", "Is the nearest chair occupied?",
                         "Visit the door then an available desk", "Go to a free seat near the board"):
            with self.subTest(question=question):
                r.handle("Visit the board then the screen")
                self.assertTrue(r.proposed)
                r.handle(question, semantic=True)
                self.assertIn("occupied", c.say.call_args.args[0])
                r.handle("yes")
                self.assertFalse(r.proposed or r.drive.key or r.queue or r.saved)
                self.assertTrue(c.dialogue_requests.empty())

    def test_occupancy_question_preserves_trip_but_replacement_withdraws_it(self):
        r = self.room
        r.handle("Go to the board")
        r.handle("Are there any vacant chairs?", semantic=True)
        self.assertEqual(r.drive.key, "board")
        r.handle("Actually go to the nearest empty seat instead", semantic=True)
        self.assertFalse(r.drive.key or r.saved or r.proposed or r.queue)
        r.handle("resume")
        self.assertFalse(r.drive.key)

    def test_seat_binding_cannot_drift_during_confirmation(self):
        self.move_chair()
        self.room.accept(Plan(("go_moved_chair",), confirm=True), "approach that seat")
        self.move_chair("chair_1R_2", (-2.8, 0.1), start=3)
        self.room.handle("yes")
        self.assertEqual(self.room.drive.key, "chair_1L_1")

    def test_relative_targets_recomputed_and_map_questions(self):
        room = self.room
        room.handle("How many chairs are there?")
        self.assertIn("16", self.c.say.call_args.args[0])
        room.handle("Face the closest chair")
        self.assertTrue(room.drive.key.startswith("chair_"))
        first = room.drive.key
        room.cancel()
        self.c.gps.getValues.return_value = (-3.8, 0.1, 0)
        room.handle("Face the closest chair")
        self.assertNotEqual(room.drive.key, first)
        self.assertTrue(room.drive.face_only)

    def test_compound_request_uses_evidence_and_requires_confirmation(self):
        room, c = self.room, self.c
        self.move_chair()
        room.handle("Go to the chair that just moved then turn towards the presentation "
                    "screen and explain what today's lecture is about")
        self.assertFalse(room.drive.key)
        self.assertEqual(room.proposed, ("go_chair_1L_1", "go_screen", "inspect_slide", "explain_heading"))
        room.handle("no")
        self.assertFalse(room.proposed)
        self.assertFalse(room.drive.key)
        room.current, room.queue = "inspect_slide", ["explain_heading"]
        room.question = "Read the slide and explain it"
        job = Request(c.dialogue_epoch, room.question, (), "", (1, 1, bytes(4)), slide=True)
        room.receive(job, Plan(heading="Gravity"))
        self.assertEqual(c.dialogue_requests.get_nowait().explain, "Gravity")
        self.assertFalse(room.queue)
        self.assertFalse(room.offer)
        self.assertIsNone(direct_plan("Don't go to the desk and explain the topic"))
        self.assertIsNone(direct_plan("Imagine going to the desk and read the slide"))

    def read_lesson(self):
        r, c = self.room, self.c
        c.describe_scene.return_value = "Floor mode"
        c.last_speaker_playback_state = False
        r.accept(Plan(("go_screen", "inspect_slide"), confirm=True), "Read the slide")
        r.handle("yeah go ahead")
        self.assertEqual(r.drive.key, "screen")
        r.drive.cancel()
        r.current, r.queue, c.action = "inspect_slide", [], None
        job = Request(c.dialogue_epoch, "read", (), "", (1, 1, bytes(4)), slide=True)
        r.receive(job, Plan(response="Would you like an explanation?", heading="Orbital mechanics"))

    def test_follow_up_is_grounded_and_cannot_leak_into_planner(self):
        self.read_lesson()
        r, c = self.room, self.c
        r.handle("Yes please")
        job = c.dialogue_requests.get_nowait()
        r.receive(job, Plan(response="Picture a satellite."))
        r.handle("Could you put that in simpler words?", semantic=True)
        follow = c.dialogue_requests.get_nowait()
        with patch("core.classroom_plan.request_structured") as model, patch(
            "core.classroom.request_structured", return_value='{"answer":"A falling ball."}'
        ) as voice:
            self.assertEqual(follow.run().response, "A falling ball.")
            model.assert_not_called()
            voice.assert_called_once()
            context = json.loads(voice.call_args.args[0][-1]["content"])
            self.assertEqual(context["previous"], "Picture a satellite.")
            self.assertEqual(context["heading"], "Orbital mechanics")
            self.assertEqual(context["question"], follow.text)
        self.assertFalse(r.drive.key)
        self.assertEqual(c.dialogue_history, [])

    def test_topic_switch_follow_up_uses_recent_context_without_stale_slide(self):
        self.read_lesson()
        r, c = self.room, self.c
        r.handle("Why is the sky blue?", semantic=True)
        first = c.dialogue_requests.get_nowait()
        self.assertEqual(first.explain, "Orbital mechanics")
        r.receive(first, Plan(response="Air scatters blue light."))
        r.handle("Can you say that more simply?", semantic=True)
        follow = c.dialogue_requests.get_nowait()
        with patch("core.classroom.request_structured", return_value='{"answer":"Blue light spreads."}') as model:
            r.receive(follow, follow.run())
            context = json.loads(model.call_args.args[0][-1]["content"])
            self.assertFalse(context["heading"])
            self.assertEqual(context["prior_question"], first.text)
            self.assertEqual(context["previous"], "Air scatters blue light.")
        self.assertEqual(r.topic, "Orbital mechanics")
        self.assertFalse(c.dialogue_history or r.proposed or r.drive.key)
        r.handle("Why is it red at sunset?", semantic=True)
        next_question = c.dialogue_requests.get_nowait()
        self.assertEqual(next_question.prior_question, "Why is the sky blue?")
        self.assertEqual(next_question.prior_explanation, "Blue light spreads.")

    def test_lesson_introduction_requires_a_definition_and_a_distinct_example(self):
        content = {"meaning": "Gravity attracts masses.", "example": "A dropped ball falls."}
        for question in ("Yes please", INTRO_REQUEST):
            with self.subTest(question=question), patch("core.classroom.request_structured") as model:
                model.return_value = json.dumps(content)
                job = Request(1, question, (), "", explain="Gravitation")
                result = job.run()
                self.assertEqual(result.response, "Gravity attracts masses. A dropped ball falls.")
                self.assertFalse(result.steps)
                messages, schema = model.call_args.args
                self.assertEqual(json.loads(messages[-1]["content"]), {"heading": "Gravitation"})
                self.assertEqual(set(schema["properties"]), {"meaning", "example"})
                model.assert_called_once()

    def test_invalid_lesson_intro_has_one_retry_and_never_proposes_an_action(self):
        job = Request(1, "Yes", (), "", explain="Move to the door")
        content = {"meaning": "Inertia resists acceleration.", "example": "Inertia resists acceleration."}
        with patch("core.classroom.request_structured", side_effect=[
            json.dumps(dict(content, steps=["go_door"])), json.dumps(content)
        ]) as model, self.assertRaises(DialogueError):
            job.run()
        self.assertEqual(model.call_count, 2)

    @patch("core.classroom.request_structured")
    def test_new_subject_does_not_copy_a_previous_illustration_or_the_slide(self, model):
        for question in ("How does a compass work?", "Why is the sky blue?", "What is evaporation?"):
            with self.subTest(question=question):
                old = "A compass points north."
                job = Request(0, question, (), "", explain="Motion",
                              prior_question="Could you give me another example?", prior_explanation=old)
                model.return_value = '{"answer":"I can explain the principle."}'
                self.assertFalse(job.run().steps)
                data = json.loads(model.call_args.args[0][-1]["content"])
                self.assertEqual(data, dict(heading="", prior_question="", previous="", question=question))
                self.assertEqual(job.prior_explanation, old)

    @patch("core.classroom.request_structured", return_value='{"answer":"The same mechanism also applies here."}')
    def test_dependent_turn_retains_the_subject_and_previous_answer(self, model):
        for question in ("Why does that happen?", "How does it work?", "What about rain?",
                         "What did we just talk about?"):
            with self.subTest(question=question):
                previous = "Condensation can produce droplets."
                prior = "How do clouds form?"
                job = Request(0, question, (), "", explain="Motion", prior_question=prior,
                              prior_explanation=previous)
                self.assertFalse(job.run().steps)
                data = json.loads(model.call_args.args[0][-1]["content"])
                self.assertEqual(data["previous"], previous)
                self.assertEqual(data["prior_question"], prior)

    @patch("core.classroom.request_structured")
    def test_new_example_keeps_the_last_explanation_without_reviving_the_slide(self, model):
        previous = "Condensation can produce droplets on cold glass."
        question = "Can you give another example?"
        job = Request(1, question, (), "", explain="Motion", prior_question="Why is it wet?",
                      prior_explanation=previous)
        model.side_effect = ['{"setting":"room","answer":"Could you pick a place?"}',
                             '{"setting":"bathroom","answer":"Moist air cools on the mirror and forms fine droplets."}']
        response = job.run()
        messages, schema = model.call_args.args
        self.assertEqual(schema["required"], ["setting", "answer"])
        self.assertEqual(json.loads(messages[-1]["content"]), {"fact_to_illustrate": previous, "request": question})
        self.assertIn("mirror", response.response)
        self.assertFalse(response.steps)
        self.assertEqual(model.call_count, 2)

    def test_open_question_only_accepts_a_spoken_reply(self):
        h = (("user", "How do clouds form?"), ("assistant", "Water condenses."))
        job = Request(0, "What about rain?", h, "")
        with patch("core.classroom.request_structured", return_value='{"answer":"Rain falls."}') as model:
            self.assertEqual(job.run().response, "Rain falls.")
            messages, schema = model.call_args.args
            self.assertEqual(set(schema["properties"]), {"answer"})
            self.assertEqual(json.loads(messages[-1]["content"])["previous"], h[1][1])
            model.return_value = '{"answer":"Okay.","steps":["go_door"]}'
            self.assertFalse(job.run().steps)
            model.side_effect = ['{"answer":"truncated', '{"answer":"Rain falls."}']
            self.assertEqual(job.run().response, "Rain falls.")

    @patch("core.classroom.request_structured")
    def test_reversed_comparison_in_a_second_example_is_retried(self, model):
        job = Request(0, "Another example please", (), "", explain="Motion",
                      prior_explanation="A heavier load takes more force to accelerate at the same rate.")
        bad = '{"answer":"The heavier cart requires less force."}'
        model.side_effect = [bad, '{"answer":"A loaded truck needs more force."}']
        self.assertIn("more force", job.run().response)
        retry = json.loads(model.call_args.args[0][-1]["content"])
        self.assertEqual(retry["required_phrase"], "more force")
        model.side_effect = [bad, bad]
        self.assertNotIn("less force", job.run().response)
        model.side_effect = [bad]
        question = Request(1, "And for a lighter cart?", (), "", explain="Motion",
                           prior_explanation=job.prior_explanation)
        self.assertIn("less force", question.run().response)

    def test_repeated_explanation_is_retried(self):
        job = Request(0, "Give me an example", (), "", explain="Gravity",
                      prior_explanation="Picture a satellite.")
        with patch("core.classroom.request_structured", side_effect=[
            '{"answer":"Picture a satellite."}', '{"answer":"Imagine dropping a ball."}',
        ]) as voice:
            self.assertEqual(job.run().response, "Imagine dropping a ball.")
            self.assertEqual(voice.call_count, 2)

    @patch("core.classroom.request_structured")
    def test_lesson_example_keeps_the_principle_and_rejects_a_copied_sentence(self, model):
        first = "Friction slows sliding objects. A puck slides further on ice."
        question = "Come back and give me an everyday example."
        job = Request(1, question, (), "", explain="Friction", prior_explanation=first)
        model.side_effect = ['{"object":"ice rink","answer":"A puck slides further on ice."}',
                             '{"object":"bicycle","answer":"Bicycle brakes rub the rim to slow the wheel."}']
        reply = job.run()
        self.assertIn("Bicycle brakes", reply.response)
        self.assertFalse(reply.steps)
        retry = json.loads(model.call_args.args[0][-1]["content"])
        self.assertEqual(retry["principle"], "Friction slows sliding objects.")
        self.assertEqual(retry["heading"], "Friction")
        self.assertEqual(retry["question"], question)
        self.assertNotIn("puck", repr(retry))
        self.assertEqual(model.call_args.args[1]["required"], ["object", "answer"])

    @patch("core.classroom.request_structured")
    def test_second_example_changes_the_object_and_never_routes_the_subject(self, model):
        first = "Masses attract one another. A falling apple accelerates toward Earth."
        job = Request(1, "Another example please", (), "", explain="Gravitation", prior_explanation=first)
        model.side_effect = ['{"object":"apple","answer":"An apple falls from a branch."}',
                             '{"object":"ball","answer":"Gravity pulls a ball back to the ground.","steps":["go_door"]}']
        reply = job.run()
        self.assertIn("ball", reply.response)
        self.assertFalse(reply.steps)
        self.assertEqual(model.call_count, 2)

    @patch("core.classroom.request_structured")
    def test_no_third_generation_or_old_example_after_two_duplicates(self, model):
        previous = "A rolling ball keeps moving."
        model.return_value = json.dumps({"answer": previous})
        response = Request(1, "Could you give another example?", (), "",
                           explain="Motion", prior_explanation=previous).run()
        self.assertFalse(response.steps)
        self.assertIn("?", response.response)
        self.assertNotIn(previous, response.response)
        self.assertEqual(model.call_count, 2)

    def test_teaching_return_needs_consent_and_waits_for_speech(self):
        self.read_lesson()
        r, c = self.room, self.c
        r.offer = False
        r.accept(Plan(("discuss_topic", "return_origin"), confirm=True), "Explain and come back")
        self.assertFalse(r.drive.key)
        r.handle("Yes")
        job = c.dialogue_requests.get_nowait()
        self.assertEqual(job.text, "explain")
        r.update()
        self.assertFalse(r.drive.key)
        c.gps.getValues.return_value = (1.65, 0.0, 0.0)
        r.receive(job, Plan(response="Imagine a ball."))
        c.robot.getTime.return_value = 3
        c.last_speaker_playback_state = True
        r.update()
        self.assertFalse(r.drive.key)
        c.last_speaker_playback_state = False
        r.update()
        self.assertEqual(r.drive.key, "origin")
        self.assertEqual(r.drive.departure.stand, START)

    def test_countermand_while_speaking_clears_travel_and_late_reply(self):
        self.read_lesson()
        r, c = self.room, self.c
        c.cancel_pending_dialogue.side_effect = lambda: setattr(c, "dialogue_epoch", c.dialogue_epoch + 1)
        r.offer = False
        r.accept(Plan(("discuss_topic", "return_origin"), confirm=True), "Explain and return")
        r.handle("Yes")
        job = c.dialogue_requests.get_nowait()
        self.assertEqual(r.queue, ["return_origin"])
        r.handle("Never mind")
        r.receive(job, Plan(response="Superseded answer"))
        r.update()
        self.assertFalse(r.drive.key or r.current or r.queue)
        self.assertFalse(r.last_explanation)

    def test_semantic_slide_request_and_follow_up_do_not_replay_navigation(self):
        r, c = self.room, self.c
        r.handle("What are we studying today?", semantic=True)
        self.assertFalse(r.proposed)
        self.assertEqual(c.dialogue_requests.get_nowait().text, "What are we studying today?")
        self.read_lesson()
        r.handle("Explain the topic", semantic=True)
        self.assertTrue(c.dialogue_requests.get_nowait().explain)
        self.assertFalse(r.proposed or r.drive.key)

    def test_stale_lesson_never_releases_a_return(self):
        self.read_lesson()
        r, c = self.room, self.c
        r.offer = False
        c.robot.getTime.return_value = r.topic_until - 1
        r.accept(Plan(("return_origin",), confirm=True), "Come back")
        c.robot.getTime.return_value += 2
        r.handle("Yes")
        self.assertFalse(r.proposed)
        self.assertFalse(r.drive.key)

    def test_unreadable_slide_aborts_explanation(self):
        room = self.room
        room.current, room.queue = "inspect_slide", ["explain_heading"]
        job = Request(self.c.dialogue_epoch, "read and explain", (), "", (1, 1, bytes(4)), slide=True)
        room.receive(job, Plan(response="Unreadable"))
        self.assertTrue(self.c.dialogue_requests.empty())
        self.assertFalse(room.queue)
        self.assertFalse(room.topic)

    def test_moved_chair_affects_path(self):
        room = self.room
        room.handle("go to the back of the room")
        self.assertEqual(len(room.drive.route), 1)
        room.drive.nodes["chair_1L_1"].getPosition.return_value = (-1.3, -0.39, 0)
        self.c.robot.getTime.return_value = 1.5
        room.update()
        self.assertEqual(room.drive.replans, 1)
        self.assertGreater(len(room.drive.route), 1)

    def test_rear_goal_stays_outside_sonar_threshold(self):
        back = self.room.drive.places["back"]
        self.assertGreater(back.stand[0] - (-4.65) - 0.205, 0.50)

    def test_standalone_return_is_not_a_tour(self):
        self.room.handle("Come back")
        self.assertEqual(self.room.drive.key, "home")
        self.assertIsNone(self.room.tour)

    def test_edit_future_stop_on_the_move_retains_gestures_origin_and_confirmation(self):
        r, c = self.room, self.c
        r.handle("Visit the door and wave, then the board and nod, then come back")
        r.handle("yes")
        origin = r.tour.origin
        c.gps.getValues.return_value = (1.0, .05, 0)
        r.handle("Could you replace the board with the bookshelf please?", semantic=True)
        self.assertFalse(r.drive.key or r.queue or r.saved)
        self.assertEqual(r.proposed, ("go_door", "wave", "go_shelf", "nod", "return_origin"))
        self.assertIn("return to where I started", c.say.call_args.args[0])
        r.handle("yes")
        self.assertEqual((r.drive.key, r.queue), ("door", ["wave", "go_shelf", "nod", "return_origin"]))
        self.assertIs(r.tour.origin, origin)
        r.handle("skip this stop")
        self.assertEqual((r.drive.key, r.queue), ("shelf", ["nod", "return_origin"]))

    def test_named_skip_removes_only_its_gestures_and_reindexes_pending_relations(self):
        r = self.room
        r.handle("Visit the door, then the board and wave, then the desk closest to the door and nod")
        r.handle("Skip the board")
        self.assertEqual(r.proposed, ("go_door", "go_1L", "nod"))
        self.assertEqual(r.tour_offer.references[0][0], 1)
        r.handle("yes")
        self.assertEqual((r.drive.key, r.queue), ("door", ["go_1L", "nod"]))

    def test_paused_edit_cannot_resume_a_replaced_stop(self):
        r = self.room
        r.handle("Visit the door and the screen in any order and wave at each stop")
        r.handle("yes")
        r.handle("pause")
        r.handle("Change the door to the board")
        self.assertTrue(r.tour_offer.flexible)
        self.assertIn("go_board", r.proposed)
        self.assertFalse(r.saved or r.drive.key)
        r.handle("no")
        r.handle("resume")
        self.assertFalse(r.drive.key or r.proposed or r.saved)

    def test_invalid_edit_cannot_authorise_an_old_offer_or_delete_a_pronoun_anchor(self):
        r = self.room
        for change in ("Replace the door with the piano", "Skip the door", "Remove the bookshelf"):
            r.handle("Visit the door, then the chair closest to it and wave")
            self.assertTrue(r.proposed)
            r.handle(change)
            r.handle("yes")
            self.assertFalse(r.drive.key or r.queue or r.proposed)

    def test_edit_during_arrival_does_not_revisit_the_completed_destination(self):
        r = self.room
        r.handle("Visit the board and nod then the door and wave then come back")
        r.handle("yes")
        r.current = None
        r.drive.cancel()
        r.handle("Switch the door for the screen")
        self.assertEqual(r.proposed, ("nod", "go_screen", "wave", "return_origin"))
        self.assertIn("nod here", self.c.say.call_args.args[0])
        r.handle("yes")
        self.assertEqual(r.current, "nod")
        self.assertEqual(r.queue, ["go_screen", "wave", "return_origin"])

    def test_removing_the_last_visit_preserves_only_an_existing_return(self):
        r = self.room
        r.handle("Visit the door then the bookshelf and come back")
        r.handle("yes")
        start = r.tour.origin
        r.handle("skip this stop")
        r.handle("Remove the bookshelf from the route")
        self.assertEqual(r.proposed, ("return_origin",))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertIs(r.drive.departure, start)

    def test_only_the_target_exposure_can_answer_a_target_question(self):
        from core.classroom import target_exposure
        c = self.c
        c.recognition_frame = (100, 80, bytes(100 * 80 * 4))
        c.last_recognition_time = 12.75
        c.latest_recognition = {"scene-board": (20, 20), "scene-screen": (70, 20)}
        c.recognition_boxes = {"scene-screen": (70, 20, 20, 20)}
        self.assertIsNone(target_exposure(c, "board", 13, 12))
        self.assertIsNone(target_exposure(c, "screen", 13, 12.9))
        self.assertIsNone(target_exposure(c, "screen", 12.6, 12))
        self.assertIsNone(target_exposure(c, "screen", 15, 12))
        self.assertLess(target_exposure(c, "screen", 13, 12)[0], 100)
        for box in ((-1, 30, 60, 20), (20, 20, 4, 4), (math.nan, 20, 20, 20)):
            c.recognition_boxes["scene-board"] = box
            self.assertIsNone(target_exposure(c, "board", 13, 12))

    def test_broad_view_does_not_crop_the_last_destination(self):
        c, r = self.c, self.room
        r.last_place = "board"
        r.accept(Plan(("inspect",)), "Describe this view")
        c.robot.getTime.return_value = 2.0
        c.camera.getWidth.return_value = c.camera.getHeight.return_value = 80
        c.camera.getImage.return_value = bytes(80 * 80 * 4)
        c.recognition_boxes = {"scene-board": (15, 15, 20, 20)}
        r.update()
        self.assertEqual(c.dialogue_requests.get_nowait().frame[:2], (80, 80))

    def test_route_question_reports_the_real_path_without_moving(self):
        r = self.room
        r.handle("Which chair has the shortest route from here?")
        self.assertIn("metres of driving", self.c.say.call_args.args[0])
        self.assertTrue(r.mentioned.startswith("chair_"))
        self.assertFalse(r.drive.key or r.proposed)
        r.handle("Go to the easiest student desk to reach and nod")
        first = r.proposed[0]
        self.assertEqual(r.proposed[1:], ("nod",))
        self.assertIn("metres", self.c.say.call_args.args[0])
        self.c.gps.getValues.return_value = (-3.7, 0, 0)
        r.handle("yes")
        self.assertFalse(r.drive.key)
        self.assertNotEqual(r.proposed[0], first)
        self.assertIn("selection changed", self.c.say.call_args.args[0])
        r.handle("yes")
        self.assertTrue(r.drive.key.startswith("4"))
        self.assertEqual(r.queue, ["nod"])

    def test_nearest_seat_is_rechecked_before_actuation(self):
        r = self.room
        r.accept(Plan(("go_nearest_chair",)), "Go to the nearest chair")
        self.assertTrue(r.proposed[0].startswith("go_chair_"))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertTrue(r.drive.key.startswith("chair_"))

    def test_spoken_order_governs_stops_and_gestures_without_punctuation(self):
        r = self.room
        r.handle("Before you go to the board visit the shelf and wave", semantic=True)
        self.assertEqual(r.proposed, ("go_shelf", "wave", "go_board"))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertEqual(r.drive.key, "shelf")
        r.handle("pause")
        r.handle("After visiting the door, nod and visit the windows", semantic=True)
        self.assertEqual(r.proposed, ("go_door", "nod", "go_windows"))
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertEqual(r.drive.key, "door")
        self.assertEqual(r.queue, ["nod", "go_windows"])
        r.handle("Actually, go to the screen instead", semantic=True)
        self.assertFalse(r.drive.key or r.queue)
        self.assertEqual(r.proposed, ("go_screen",))
        r.handle("yes")
        self.assertEqual(r.drive.key, "screen")
        self.assertFalse(r.queue or r.saved)

    def test_interleaved_visit_preserves_grouped_gestures_and_original_departure(self):
        r = self.room
        r.handle("Visit the door and wave then the bookshelf and nod and come back")
        r.handle("yes")
        origin = r.tour.origin
        r.handle("Could you add a stop at the board after the door?")
        self.assertFalse(r.drive.key or r.current or r.saved)
        self.assertEqual(r.proposed, ("go_door", "wave", "go_board", "go_shelf", "nod", "return_origin"))
        r.handle("yes")
        r.handle("pause")
        r.handle("Actually, insert the screen before the bookshelf")
        self.assertEqual(r.proposed, ("go_door", "wave", "go_board", "go_screen", "go_shelf", "nod", "return_origin"))
        self.assertFalse(r.saved or r.drive.key)
        r.handle("yes")
        self.assertIs(r.tour.origin, origin)

    def test_relative_order_stops_optimisation_and_reindexes_spatial_references(self):
        r = self.room
        r.handle("Visit the board and the screen in any order")
        r.handle("Add the door before the screen")
        self.assertFalse(r.tour_offer.flexible)
        self.assertEqual(r.proposed, ("go_board", "go_door", "go_screen"))
        r.handle("no")
        r.handle("Visit the door then the chair nearest the bookshelf")
        original = r.proposed
        r.handle("Include the board before the door")
        self.assertEqual(r.proposed, ("go_board", *original))
        self.assertEqual(r.tour_offer.references[0][0], 2)
        r.handle("yes")
        self.assertEqual(r.drive.key, "board")
        self.assertEqual(tuple(r.queue), original)

    def test_unsafe_insertion_cannot_leave_an_old_yes_pending(self):
        r = self.room
        for prompt, edit in (
            ("Visit the board and the screen", "Add the piano after the board"),
            ("Visit the board and the screen", "Add the door before the piano"),
            ("Visit the board and the screen", "Add the board before the screen"),
            ("Visit the board and the door then the board", "Add the screen after the board"),
            ("Visit the board, the screen, the door and the bookshelf", "Add the windows after the door"),
            ("Visit the door then the chair nearest to it", "Add the screen after the door"),
        ):
            with self.subTest(edit=edit):
                r.handle(prompt)
                self.assertTrue(r.proposed)
                r.handle(edit)
                r.handle("yes")
                self.assertFalse(r.drive.key or r.proposed or r.queue)

    def test_expired_or_ambiguous_edits_do_not_move_the_robot(self):
        r, c = self.room, self.c
        r.handle("Visit the board, then the door and the screen")
        c.robot.getTime.return_value = r.expires + 1
        r.handle("Replace the board with the bookshelf")
        self.assertFalse(r.proposed or r.drive.key)
        r.handle("Visit the board then the door and then the board")
        self.assertTrue(r.proposed)
        r.handle("Replace the board with the bookshelf")
        r.handle("yes")
        self.assertFalse(r.proposed or r.drive.key)
        r.handle("Visit the board then the door in any order")
        r.handle("Replace the board with the door")
        r.handle("yes")
        self.assertFalse(r.proposed or r.drive.key)

    def test_tour_binds_the_confirmed_pose_and_keeps_it_after_pause(self):
        r, c = self.room, self.c
        r.handle("Could you visit the bookshelf, wave, then the door and nod, and come back?",
                 semantic=True)
        self.assertEqual(r.proposed, ("go_shelf", "wave", "go_door", "nod", "return_origin"))
        self.assertFalse(r.drive.key)
        c.gps.getValues.return_value = (1.0, 0.05, 0)
        r.handle("yes")
        origin = r.tour.origin
        self.assertEqual(origin.stand, (1.0, .05))
        self.assertFalse(r.tour.flexible)
        self.assertEqual(r.drive.key, "shelf")
        r.handle("What's next?")
        self.assertIn("wave", c.say.call_args.args[0])
        self.assertEqual(r.drive.key, "shelf")
        r.handle("pause")
        self.assertFalse(r.drive.key)
        c.gps.getValues.return_value = (0.15, 0, 0)
        r.handle("resume")
        self.assertIs(r.tour.origin, origin)
        r.handle("skip this stop")
        self.assertEqual((r.drive.key, r.queue), ("door", ["nod", "return_origin"]))
        r.handle("skip this one")
        self.assertEqual(r.drive.key, "origin")
        self.assertIs(r.drive.departure, origin)
        r.handle("cancel the trip")
        r.handle("resume")
        self.assertFalse(r.drive.key or r.queue or r.saved)

    def test_unpunctuated_voice_list_and_a_gesture_at_each_stop(self):
        r = self.room
        r.handle("visit the door the screen and the board in any order and nod at each stop then come back",
                 semantic=True)
        self.assertEqual(r.proposed, ("go_door", "nod", "go_screen", "nod", "go_board", "nod", "return_origin"))
        self.assertFalse(r.drive.key)
        r.handle("no")
        r.handle("visit the back of the room the door and the screen in any order", semantic=True)
        self.assertEqual(r.proposed, ("go_back", "go_door", "go_screen"))
        r.handle("no")
        r.handle("visit the door the piano and the board in any order", semantic=True)
        self.assertFalse(r.proposed or r.drive.key)

    def test_flexible_tour_scores_real_paths_and_keeps_gestures_together(self):
        r, c = self.room, self.c
        r.handle("Visit the bookshelf and wave, then the door and nod in any order")
        self.assertFalse(r.drive.key)
        r.handle("yes")
        self.assertEqual((r.current, r.queue), ("go_door", ["nod", "go_shelf", "wave"]))
        r.handle("skip the current stop")
        self.assertEqual((r.current, r.queue), ("go_shelf", ["wave"]))
        r.handle("skip this stop")
        self.assertFalse(r.current or r.queue or r.saved)
        c.command.assert_not_called()

    def test_flexible_tour_postpones_obstructed_stop_but_never_omits_it(self):
        r, c = self.room, self.c
        r.handle("Visit the board and nod then the screen and wave in any order")
        r.handle("yes")
        original = r.drive.key
        other = "board" if original == "screen" else "screen"
        gestures = {"board": "nod", "screen": "wave"}
        r.drive.nodes["chair_3L_1"].getPosition.return_value = (*r.drive.places[original].stand, 0)
        c.robot.getTime.return_value += .3
        r.update()
        self.assertEqual(r.drive.key, other)
        self.assertEqual(r.queue, [gestures[other], "go_" + original, gestures[original]])
        self.assertIn("blocked", c.say.call_args.args[0])
        c.recover.assert_not_called()

    def obstruct_single_visit(self):
        r, c = self.room, self.c
        r.handle("Go to the board")
        if r.proposed:
            r.handle("yes")
        self.assertEqual(r.drive.key, "board")
        self.assertFalse(r.tour)
        seat = r.drive.nodes["chair_3L_1"].getPosition
        previous = seat.return_value
        seat.return_value = (*r.drive.places["board"].stand, 0)
        c.robot.getTime.return_value += .3
        r.update()
        self.assertIsNotNone(r.drive.clearance_deadline)
        c.tracks.assert_called_with(0, 0)
        seat.return_value = previous

    def test_single_visit_restarts_after_a_stable_clearance(self):
        r, c = self.room, self.c
        self.obstruct_single_visit()
        c.robot.getTime.return_value += .3
        r.update()
        self.assertFalse(r.drive.route)
        c.robot.getTime.return_value += .3
        r.update()
        self.assertTrue(r.drive.route)
        self.assertEqual(r.drive.key, "board")
        self.assertIsNone(r.drive.clearance_deadline)
        self.assertEqual(r.drive.progress_at, c.robot.getTime())

    def test_cancel_during_a_single_wait_cannot_restore_the_destination(self):
        r, c = self.room, self.c
        self.obstruct_single_visit()
        r.cancel()
        for _ in range(3):
            c.robot.getTime.return_value += .3
            r.update()
        self.assertIsNone(r.drive.clearance_deadline)
        self.assertFalse(r.drive.key or r.queue or r.drive.route)

    def obstruct_first_visit(self):
        r, c = self.room, self.c
        r.handle("Visit the board and nod then the screen and wave then come back")
        r.handle("yes")
        seat = r.drive.nodes["chair_3L_1"].getPosition
        previous = seat.return_value
        seat.return_value = (*r.drive.places["board"].stand, 0)
        c.robot.getTime.return_value += .3
        r.update()
        self.assertIsNotNone(r.drive.clearance_deadline)
        self.assertFalse(r.drive.route)
        c.tracks.assert_called_with(0, 0)
        r.map_answer("route_progress", "")
        self.assertIn("waiting", c.say.call_args.args[0])
        return seat, previous

    def test_fixed_visit_waits_for_stable_map_and_range_before_restarting(self):
        r, c = self.room, self.c
        seat, previous = self.obstruct_first_visit()
        origin = r.tour.origin
        seat.return_value = previous
        c.robot.getTime.return_value += .3
        r.update()
        self.assertFalse(r.drive.route)
        c.range_sensor.getValue.return_value = .25
        c.robot.getTime.return_value += .3
        r.update()
        self.assertFalse(r.drive.route)
        c.tracks.assert_called_with(0, 0)
        c.range_sensor.getValue.return_value = 1.5
        c.robot.getTime.return_value += .3
        r.update()
        self.assertTrue(r.drive.route)
        self.assertIsNone(r.drive.clearance_deadline)
        self.assertEqual(r.tour.origin, origin)
        self.assertEqual(r.current, "go_board")
        self.assertEqual(r.queue, ["nod", "go_screen", "wave", "return_origin"])
        c.recover.assert_not_called()

    def test_edited_trip_cannot_restart_when_old_path_reopens(self):
        r, c = self.room, self.c
        seat, previous = self.obstruct_first_visit()
        r.handle("Replace the board with the door")
        seat.return_value = previous
        for _ in range(16):
            c.robot.getTime.return_value += .3
            r.update()
        self.assertFalse(r.drive.key or r.current or r.saved)
        self.assertIsNone(r.drive.clearance_deadline)
        self.assertEqual(r.proposed, ("go_door", "nod", "go_screen", "wave", "return_origin"))
        r.handle("yes")
        self.assertEqual(r.drive.key, "door")

    def test_blocked_trip_times_out_without_skipping_a_required_visit(self):
        r, c = self.room, self.c
        self.obstruct_first_visit()
        c.robot.getTime.return_value = r.drive.clearance_deadline
        r.update()
        c.stop.assert_called_once_with("classroom_blocked", announce=False)
        self.assertFalse(r.drive.route)
        c.tracks.assert_called_with(0, 0)

    def test_clearance_wait_cannot_override_a_sensor_failure(self):
        r, c = self.room, self.c
        seat, previous = self.obstruct_first_visit()
        seat.return_value = previous
        c.range_fault_injected = True
        for _ in range(10):
            c.robot.getTime.return_value += .3
            r.update()
            if c.stop.called:
                break
        c.stop.assert_called_once_with("classroom_sensor_fault", announce=False)
        self.assertFalse(r.drive.route)

    def test_first_complete_map_after_startup_is_a_baseline_not_a_change(self):
        c = self.c
        seat = self.room.drive.nodes["chair_1L_1"]
        position = seat.getPosition.return_value
        seat.getPosition.return_value = None
        r = Classroom(c)
        self.assertFalse(r.drive.map_valid or r.memory.stable)
        r.handle("How many chairs are in this room?")
        self.assertIn("can't check", c.say.call_args.args[0])
        seat.getPosition.return_value = position
        c.robot.getTime.return_value += .3
        r.update()
        self.assertTrue(r.drive.map_valid)
        self.assertEqual(r.drive.rects, r.memory.stable)
        self.assertFalse(r.memory.changes or r.memory.pending)
        r.handle("How many chairs are in this room?")
        self.assertIn("16 chairs", c.say.call_args.args[0])

    def test_removed_node_is_reacquired_only_after_failing_the_current_sample(self):
        drive = self.room.drive
        old = drive.nodes["chair_1L_1"]
        old.getPosition.side_effect = ValueError("NULL pointer access")
        self.c.robot.getFromDef.side_effect = world_nodes().__getitem__
        drive.refresh()
        self.assertFalse(drive.map_valid)
        drive.refresh()
        self.assertTrue(drive.map_valid)
        self.assertIsNot(drive.nodes["chair_1L_1"], old)

    def test_incomplete_map_cannot_authorise_departure_from_cached_positions(self):
        r, c = self.room, self.c
        seat = r.drive.nodes["chair_1L_1"]
        orientation = seat.getOrientation.return_value
        saved = r.drive.rects
        seat.getOrientation.return_value = None
        r.handle("Visit the door and the board in any order")
        r.handle("yes")
        self.assertFalse(r.drive.map_valid or r.drive.key or r.drive.route)
        self.assertIs(saved, r.drive.rects)
        c.stop.assert_called_with("classroom_sensor_fault", announce=False)
        r.cancel()
        r.handle("Where is the board?")
        self.assertIn("can't get my position", c.say.call_args.args[0])
        seat.getOrientation.return_value = orientation
        c.robot.getTime.return_value += .3
        r.update()
        self.assertTrue(r.drive.map_valid)
        self.assertFalse(r.drive.key or r.current or r.queue)

    def test_invalid_furniture_sample_stops_an_active_route_and_a_clearance_wait(self):
        for waiting in (False, True):
            with self.subTest(waiting=waiting):
                r, c = self.room, self.c
                if waiting:
                    self.obstruct_first_visit()
                else:
                    r.handle("Go to the screen")
                seat = r.drive.nodes["chair_1L_1"].getPosition
                valid = seat.return_value
                seat.return_value = (math.nan, 0, 0)
                c.robot.getTime.return_value += .3
                r.update()
                c.tracks.assert_called_with(0, 0)
                c.stop.assert_called_once_with("classroom_sensor_fault", announce=False)
                self.assertFalse(r.drive.map_valid)
                r.cancel()
                seat.return_value = valid
                c.stop.reset_mock()

    def test_blockage_cannot_loop_or_reorder_a_strict_tour(self):
        for order, count in ((" in any order", 2), ("", 1)):
            r, c = self.room, self.c
            r.cancel()
            c.recover.reset_mock()
            r.handle("Visit the board then the screen" + order)
            r.handle("yes")
            with patch.object(r.drive, "step", return_value="blocked"):
                for _ in range(count):
                    r.update()
            c.recover.assert_called_once()
            self.assertEqual(c.recover.call_args.args[0], "blocked")

    def test_route_ignores_motion_outside_corridor_without_losing_live_map(self):
        r, c = self.room, self.c
        r.handle("Go to the back of the room")
        original = list(r.drive.route)
        for i in range(9):
            r.drive.nodes["chair_1L_1"].getPosition.return_value = (.1, -2.1 - i * .02, 0)
            c.robot.getTime.return_value += .3
            r.update()
        self.assertEqual(r.drive.replans, 0)
        self.assertEqual(r.drive.route, original)
        self.assertAlmostEqual(r.drive.rects["chair_1L_1"].y, -2.26)
        c.recover.assert_not_called()

    def test_explicit_new_job_during_tour_return_drops_every_old_action(self):
        r = self.room
        r.handle("Go to the door and wave then come back")
        r.handle("yes")
        r.handle("skip this stop")
        self.assertEqual(r.drive.key, "origin")
        r.handle("Actually go to the bookshelf and nod instead", semantic=True)
        self.assertEqual(r.proposed, ("go_shelf", "nod"))
        self.assertFalse(r.saved or r.drive.key or r.queue or r.tour)
        r.handle("no")
        r.handle("resume")
        self.assertFalse(r.drive.key or r.current or r.queue)

    def test_tour_rejects_unknown_or_overlong_requests_as_a_whole(self):
        for text in ("Visit the board, the sink and the screen in any order",
                     "Go to the door and dance then go to the board",
                     "Visit the board and the board in any order",
                     "Go to the door then the screen then the board then the shelf then the windows",
                     "Visit the screen then don't go to the door and come back"):
            with self.subTest(request=text):
                self.room.handle(text, semantic=True)
                self.assertFalse(self.room.proposed or self.room.drive.key or self.room.queue)
                self.assertTrue(self.c.dialogue_requests.empty())

    def test_pause_resume_and_cancel(self):
        room = self.room
        room.handle("Go to the board and wave")
        room.handle("hold on")
        self.assertFalse(room.drive.key)
        self.assertEqual(room.saved[0].steps, ("go_board", "wave"))
        room.handle("resume")
        self.assertEqual(room.drive.key, "board")
        self.assertEqual(room.queue, ["wave"])
        room.cancel()
        room.handle("resume")
        self.assertFalse(room.drive.key)

    def test_slide_heading_inside_camera_frustum(self):
        # Allow for the front camera offset and 45 mm route tolerance.
        elevation = math.atan2(2.355 - .55, 1.82 - .15 - .045)
        vertical_half_angle = math.atan(.75 * math.tan(SLIDE_FOV / 2))
        self.assertGreater(vertical_half_angle + .18, elevation + .02)

    def test_zoom_restored_on_cancel_and_camera_request(self):
        c, room = self.c, self.room
        c.camera.getFov.return_value = 1.95
        c.camera.getWidth.return_value = c.camera.getHeight.return_value = 1
        c.camera.getImage.return_value = bytes(4)
        room.accept(Plan(("inspect_slide",)), "read the slide")
        c.camera.setFov.assert_called_with(SLIDE_FOV)
        room.cancel()
        c.camera.setFov.assert_called_with(1.95)
        room.accept(Plan(("inspect_slide",)), "read the slide")
        c.robot.getTime.return_value = 2.5
        c.latest_recognition = {"scene-screen": (320, 240)}
        c.last_recognition_time = 2
        c.recognition_frame = (32, 32, bytes(32 * 32 * 4))
        c.recognition_boxes = {"scene-screen": (16, 16, 20, 20)}
        room.update()
        job = c.dialogue_requests.get_nowait()
        self.assertTrue(job.slide)
        c.camera.setFov.assert_called_with(1.95)
        room.receive(job, Plan(response="Read it", heading="Vibrations"))
        room.handle("yes please")
        self.assertEqual(c.dialogue_requests.get_nowait().explain, "Vibrations")
        self.assertFalse(room.drive.key)
        self.assertEqual(c.dialogue_history, [])

    def test_unseen_screen_cannot_report_a_title(self):
        self.room.accept(Plan(("inspect_slide",)), "read the slide")
        self.c.robot.getTime.return_value = 3.0
        self.c.latest_recognition = {}
        self.room.update()
        self.c.stop.assert_called_once_with("classroom_screen", announce=False)
        self.assertTrue(self.c.dialogue_requests.empty())

    def test_no_drive_without_permission_and_no_late_yes(self):
        self.room.handle("What are we studying today?")
        self.assertFalse(self.room.drive.key)
        self.assertEqual(self.room.proposed, ("go_screen", "inspect_slide"))
        self.c.robot.getTime.return_value = 60.0
        self.room.handle("yes")
        self.assertFalse(self.room.drive.key)

    def test_resume_preserves_inspection_question(self):
        question = "Go to the screen and tell me what is on it"
        self.room.handle(question)
        self.room.handle("hold on")
        self.room.handle("resume")
        self.assertEqual(self.room.question, question)
        self.assertEqual(self.room.queue, ["inspect"])

    def test_unfinished_negation_never_becomes_a_gesture(self):
        self.room.handle("Go to the first desk by the window and not")
        self.assertFalse(self.room.drive.key)
        self.assertTrue(self.c.dialogue_requests.empty())
        self.assertIn("repeat", self.c.say.call_args.args[0])

    def test_proposed_motion_expires_or_requires_yes(self):
        room = self.room
        plan = Plan(("go_shelf",), confirm=True)
        room.accept(plan, "take me to the books")
        self.assertFalse(room.drive.key)
        self.c.robot.getTime.return_value = 22
        room.handle("yes")
        self.assertFalse(room.drive.key)
        room.accept(plan, "take me to the books")
        room.handle("yes")
        self.assertEqual(room.drive.key, "shelf")

    def test_late_results_and_tabletop(self):
        self.room.receive(Request(0, "go", (), ""), Plan(("go_screen",)))
        self.assertFalse(self.room.drive.key)
        self.c.mode = "tabletop"
        self.room.handle("go to the windows")
        self.assertFalse(self.room.drive.key)
        self.c.emergency_stop = True
        self.room.receive(Request(1, "go", (), ""), Plan(("wave",)))
        self.c.command.assert_not_called()

    def test_stop_during_zoom_and_model_wait_clears_state(self):
        room, c = self.room, self.c
        c.camera.getFov.return_value = 1.95
        room.accept(Plan(("inspect_slide",)), "read the slide")
        c.camera.setFov.assert_called_with(SLIDE_FOV)
        # Controller stop calls room.reset() and cancels pending dialogue.
        room.reset()
        c.camera.setFov.assert_called_with(1.95)
        self.assertFalse(room.waiting_image)
        room.question = "Tell me about gravity"
        room.request("Tell me about gravity")
        job = c.dialogue_requests.get_nowait()
        self.assertEqual(job.epoch, c.dialogue_epoch)
        c.dialogue_epoch += 1
        room.cancel()
        c.say.reset_mock()
        room.receive(job, Plan(response="A late answer"))
        c.say.assert_not_called()
        self.assertFalse(room.waiting_image)

    def test_nod_follows_speech_playback_and_is_suppressed_when_busy(self):
        room, c = self.room, self.c
        c.robot.getTime.return_value = 10.0
        c.action = None
        c.last_speaker_playback_state = False
        room.current = None
        room.nod_until = 14.0
        c.head_motion.signal.reset_mock()
        room.update()
        c.head_motion.signal.assert_not_called()
        self.assertEqual(room.nod_until, 14.0)
        c.last_speaker_playback_state = True
        room.update()
        c.head_motion.signal.assert_called_once_with("nod", 10.0)
        self.assertEqual(room.nod_until, 0.0)
        self.assertTrue(
            any(call.args[:2] == ("head", "playback_nod") for call in c.log.call_args_list)
        )
        # Driving or inspecting suppresses the spontaneous nod.
        room.current = "inspect"
        room.wait_until = 999.0
        room.nod_until = 20.0
        c.head_motion.signal.reset_mock()
        room.update()
        c.head_motion.signal.assert_not_called()
        self.assertEqual(room.nod_until, 0.0)
        room.current = None
        c.action = "approach"
        room.nod_until = 20.0
        room.update()
        c.head_motion.signal.assert_not_called()
        self.assertEqual(room.nod_until, 0.0)
        c.action = None

    def test_failure_uses_a_recovery_cue_not_a_plain_reply(self):
        self.room.fail("blocked")
        self.c.stop.assert_called_with("classroom_blocked", announce=False)
        self.c.recover.assert_called_once()
        self.assertEqual(self.c.recover.call_args.args[0], "blocked")
        self.assertIn("clear path", self.c.recover.call_args.args[1])

    def test_sensor_failures_and_stall(self):
        self.room.handle("go to the screen")
        drive = self.room.drive
        self.c.range_fault_injected = True
        self.assertEqual(drive.step(self.c), "running")
        self.c.tracks.assert_called_with(0, 0)
        self.assertEqual(drive.step(self.c), "sensor_fault")
        self.c.range_fault_injected = False
        for scan in ([], None, [math.nan] * 181, [-1] * 181):
            self.c.robot.getTime.return_value += .1
            drive.lidar.getRangeImage.return_value = scan
            self.assertEqual(drive.step(self.c), "sensor_fault")
            self.c.tracks.assert_called_with(0, 0)
        self.c.robot.getTime.return_value = 15
        self.assertEqual(drive.step(self.c), "timeout")
