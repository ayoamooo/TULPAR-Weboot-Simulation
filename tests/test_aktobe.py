"""Structural and navigation checks for the independent classroom world."""
import math
from pathlib import Path
import re
import unittest

from core.dialogue import scene_navigation_interaction
from core.scene_targets import (
    CLASSROOM_TARGETS, LAB_TARGETS, SCENE_TARGETS, validate_scene_navigation,
)
from core.viewpoint import AKTOBE_VIEWS, classroom_follow, look_at_orientation

ROOT = Path(__file__).resolve().parents[1]
WORLD = (ROOT/"worlds/tulpar_aktobe.wbt").read_text(encoding="utf8")


class ClassroomTests(unittest.TestCase):
    def test_local_assets_and_collision_groups(self):
        self.assertEqual(WORLD.count("AktobeDesk {"), 8)
        self.assertEqual(WORLD.count("AktobeChair {"), 16)
        self.assertIn("DEF AKTOBE_CLASSROOM AktobeClassroom", WORLD)
        for relative in re.findall(r'EXTERNPROTO "([^"]+)"', WORLD):
            proto = ROOT/"worlds"/relative
            content = proto.read_text(encoding="utf8")
            if proto.stem.startswith("Aktobe"):
                self.assertIn("boundingObject Group", content)
                for name in re.findall(r'url \[ "([^"]+)"', content):
                    self.assertTrue((proto.parent/name).is_file(), name)

    def test_classroom_targets_are_real_recognition_nodes(self):
        self.assertEqual(len(CLASSROOM_TARGETS), 3)
        self.assertFalse(CLASSROOM_TARGETS & LAB_TARGETS)
        for key in CLASSROOM_TARGETS:
            target = SCENE_TARGETS[key]
            match = re.search(r"DEF "+target["def_name"]+r" (\w+) \{", WORLD)
            self.assertIsNotNone(match)
            source = (ROOT/"protos"/(match[1]+".proto")).read_text(encoding="utf8")
            self.assertIn(f'model "{target["model"]}" recognitionColors', source)
            self.assertNotIn("physics Physics", source)

    def test_registered_names_and_safety(self):
        for label, key in (("display", "screen"), ("screen", "screen"), ("whiteboard", "board"),
                           ("board", "board"), ("teacher's desk", "desk"), ("desk", "desk")):
            phrase = "Go to the " + label
            target = "scene-" + key
            self.assertEqual(scene_navigation_interaction(phrase).target_id, target)
            for mode, locked, visible, expected in (
                ("floor", False, {target}, None), ("floor", False, set(), "target_not_visible"),
                ("tabletop", False, {target}, "rejected_tabletop"),
                ("floor", True, {target}, "rejected_emergency_stop"),
            ):
                self.assertEqual(validate_scene_navigation(phrase, target, mode, locked, visible, .1), expected)
        self.assertIsNone(scene_navigation_interaction("What's on the board?"))

    def test_camera_envelope(self):
        for pos, target, up, _ in AKTOBE_VIEWS.values():
            self.assertTrue(all(math.isfinite(v) for v in look_at_orientation(pos, target, up)))
            self.assertLess(pos[2], 2.93)
        for position in ((1.21,0,.07), (2.65,-2.33,.85), (2.99,1.03,.07), (2.91,0,.07)):
            for step in range(32):
                for close in (True,False):
                    eye, aim = classroom_follow(position, step*math.pi/16, close)
                    self.assertLess(abs(eye[0]), 4.0)
                    self.assertLess(abs(eye[1]), 3.32)
                    self.assertTrue(.95 < eye[2] < 2.94)
                    self.assertGreater(math.dist(eye,aim), 1.55)
