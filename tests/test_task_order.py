import unittest

from core.classroom_tour import parse_tour, tour_prompt


class TaskOrderTests(unittest.TestCase):
    def test_both_temporal_directions_support_independent_gestures(self):
        for text in (
            "Before you visit the door, go to the screen and nod",
            "Visit the door after going to the screen",
            "After you go to the screen, visit the door",
            "Once you reach the screen visit the door",
            "Go to the screen before you visit the door",
        ):
            with self.subTest(text=text):
                steps, tour = parse_tour(text)
                gestures = ("nod",) if "nod" in text else ()
                self.assertEqual(steps, ("go_screen", *gestures, "go_door"))
                self.assertFalse(tour.flexible)
                prompt = tour_prompt(steps, tour)
                self.assertLess(prompt.find("screen"), prompt.find("door"))

    def test_departure_gesture_does_not_move_to_the_destination(self):
        steps, tour = parse_tour("Wave before heading to the door")
        self.assertEqual(steps, ("wave", "go_door"))
        self.assertIn("here", tour_prompt(steps, tour))
        self.assertEqual(parse_tour("After you visit the door, nod and return")[0],
                         ("go_door", "nod", "return_origin"))

    def test_never_guess_at_missing_or_conditional_steps(self):
        for text in ("Before you go to the door do not go to the screen",
                     "Go to the door after going to an unknown planet",
                     "Visit the screen before you go to the door after you go to the shelf",
                     'Repeat "Go to the board before you visit the door"',
                     "If I nod go to the door before you visit the board",
                     "Wave after you visit the board and go to the windows",
                     "Go to the board before going to the door or the screen"):
            self.assertFalse(parse_tour(text), text)

    def test_order_is_independent_of_place_names_and_punctuation(self):
        names = {"door": "exit", "board": "whiteboard", "shelf": "bookcase",
                 "windows": "windows", "screen": "projector"}
        for first, a in names.items():
            for second, b in names.items():
                if first == second:
                    continue
                for text in (f"Before going to the {b} visit the {a}",
                             f"After you visit the {a}, go to the {b}",
                             f"Visit the {b} after you reach the {a}"):
                    with self.subTest(text=text):
                        self.assertEqual(parse_tour(text)[0], ("go_" + first, "go_" + second))
