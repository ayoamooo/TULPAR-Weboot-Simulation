import re
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.command_policy import EMOTIONS
from core.showcase import Showcase
from core.visor import draw_visor, status_light, StatusLight


ROOT = Path(__file__).resolve().parents[1]


class VisorTests(unittest.TestCase):
    def test_attention_acknowledgement_works_without_opening_the_mouth(self):
        def capture(strength):
            display = Mock()
            draw_visor(display, "neutral", 1., attention=strength)
            return display.fillPolygon.call_args_list
        baseline, hearing = capture(0.), capture(1.)
        self.assertEqual(hearing[-1], baseline[-1])
        self.assertTrue(any(max(cmd.args[1]) < 60 for cmd in hearing))
        self.assertGreater(len(hearing), len(baseline))

    def test_spoken_cues_distinguish_vowels_and_pause_at_punctuation(self):
        from core.voice_feedback import aperture_at, speech_cues
        cues = speech_cues("Go, please.")
        end, duration, _ = cues[0]
        self.assertAlmostEqual(aperture_at(cues, end - duration / 2), 1)
        self.assertEqual(aperture_at(cues, end + 0.07), 0)
        self.assertEqual(aperture_at(cues, 100), 0)
        self.assertNotEqual(cues, speech_cues("I agree."))


    def test_chest_indicator_prioritises_lock_and_navigation(self):
        for locked, action, pending, speaking, expected in (
            (False, None, False, False, StatusLight.READY),
            (False, "wave", False, True, StatusLight.SPEAKING),
            (False, None, True, True, StatusLight.THINKING),
            (False, "approach", False, True, StatusLight.DRIVING),
            (False, "search_target", True, True, StatusLight.DRIVING),
            (True, "approach", True, True, StatusLight.LOCKED),
        ):
            self.assertEqual(status_light(locked=locked, action=action, pending=pending,
                                          speaking=speaking), expected)

    def test_all_expressions_draw_in_bounds_without_text(self):
        expressions = set()
        for emotion in EMOTIONS:
            for time_s, gaze, speaking in ((1, 0, False), (3.98, -1, True), (2.5, 1, False)):
                display = Mock()
                draw_visor(display, emotion, time_s, gaze=gaze, elevation=-gaze,
                           speaking=speaking, aperture=1. if speaking else 0.)
                if time_s == 1:
                    expressions.add(str(display.method_calls))
                display.drawText.assert_not_called()
                for call in display.fillOval.call_args_list:
                    x, y, rx, ry = call.args
                    self.assertTrue(0 <= x - rx < x + rx < 384)
                    self.assertTrue(0 <= y - ry < y + ry < 252)
                for call in display.fillPolygon.call_args_list:
                    xs, ys = call.args
                    self.assertEqual(len(xs), len(ys))
                    self.assertTrue(all(0 <= x < 384 for x in xs))
                    self.assertTrue(all(0 <= y < 252 for y in ys))
        self.assertEqual(len(expressions), len(EMOTIONS))

    def test_gaze_and_playback_change_display_independently(self):
        display = Mock()
        def frame(gaze, speaking):
            display.reset_mock()
            draw_visor(display, "neutral", 1, gaze=gaze, speaking=speaking, aperture=.78)
            # Measure the mouth contour. A speaking face should open at a
            # stressed vowel, without displacing either eye.
            return display.fillOval.call_args_list[0].args[0], len(display.fillPolygon.call_args_list)
        left, idle = frame(-1, False)
        right, _ = frame(1, False)
        speaking_left, active = frame(-1, True)
        self.assertGreater(right, left)
        self.assertEqual(speaking_left, left)
        self.assertGreater(active, idle)

    def test_speech_opens_one_continuous_mouth_and_tracks_the_vowel_envelope(self):
        for emotion in ("neutral", "happy", "angry", "sad"):
            openings = []
            for value in (0., .4, .75, 1.):
                display = Mock()
                draw_visor(display, emotion, 1., speaking=True, aperture=value)
                mouth = [c.args for c in display.fillPolygon.call_args_list if min(c.args[1]) > 130]
                self.assertEqual(len(mouth), 2 if value > 0 else 1)
                xs, ys = mouth[0]
                self.assertEqual(xs, xs[::-1])
                self.assertTrue(all(a <= b for a, b in zip(ys[:len(xs)//2], ys[::-1])))
                centre = len(xs)//4
                openings.append(ys[-1-centre] - ys[centre])
            self.assertEqual(sorted(set(openings)), openings)

    def test_hiding_overlay_removes_every_label_and_does_not_disable_voice(self):
        controller = Mock(voice_input_active=True)
        overlay = Showcase(controller)
        overlay.toggle_overlay()
        calls = controller.robot.setLabel.call_args_list
        self.assertEqual({call.args[0] for call in calls}, set(range(12)))
        self.assertTrue(all(call.args[1] == "" for call in calls))
        overlay.overlay()
        self.assertEqual(len(calls), 12)
        self.assertTrue(controller.voice_input_active)
        overlay.toggle_overlay()
        self.assertTrue(overlay.overlay_visible)

    def test_visual_parts_resolve_locally_and_do_not_add_physics(self):
        folder = ROOT / "protos"
        for path in [*folder.glob("*.proto"), ROOT / "worlds/tulpar_demo.wbt"]:
            source = path.read_text(encoding="utf8")
            for name in re.findall(r'"([^"]+\.(?:proto|obj))"', source):
                self.assertTrue((path.parent / name).is_file(), name)
            if path.stem.startswith("Tulpar"):
                self.assertNotRegex(source, r"\b(?:boundingObject|Physics|Solid|Robot)\b")
                self.assertEqual(source.count("{"), source.count("}"))
                self.assertEqual(source.count("["), source.count("]"))
