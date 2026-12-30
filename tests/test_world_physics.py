from pathlib import Path
import re
import unittest

from core.scene_targets import LAB_TARGETS, SCENE_TARGETS


ROOT = Path(__file__).resolve().parents[1]


class WorldPhysicsTests(unittest.TestCase):
    def test_registered_navigation_targets_exist_in_the_world(self):
        world = (ROOT / "worlds" / "tulpar_demo.wbt").read_text(encoding="utf-8")

        for target_id in LAB_TARGETS:
            target = SCENE_TARGETS[target_id]
            with self.subTest(target_id=target_id):
                self.assertRegex(world, rf"\bDEF\s+{re.escape(target['def_name'])}\s+Solid\s*\{{")
                target_block = re.search(
                    rf"\bDEF\s+{re.escape(target['def_name'])}\s+Solid\s*\{{(?P<body>.*?)\n\}}",
                    world,
                    re.DOTALL,
                )
                self.assertIsNotNone(target_block)
                self.assertRegex(
                    target_block.group("body"),
                    rf'model\s+"{re.escape(target["model"])}"',
                )

    def test_tracks_have_distinct_floor_carpet_and_table_friction(self):
        world = (ROOT / "worlds" / "tulpar_demo.wbt").read_text(encoding="utf-8")
        proto = (ROOT / "protos" / "TULPAR.proto").read_text(encoding="utf-8")

        contacts = {}
        for block in re.findall(r"ContactProperties\s*\{([^}]*)\}", world):
            first = re.search(r'material1\s+"([^"]+)"', block)
            second = re.search(r'material2\s+"([^"]+)"', block)
            friction = re.search(r"coulombFriction\s*\[\s*([0-9.]+)\s*\]", block)
            if first and second and friction:
                contacts[frozenset((first.group(1), second.group(1)))] = float(friction.group(1))

        self.assertEqual(contacts[frozenset(("track", "floor"))], 0.85)
        self.assertEqual(contacts[frozenset(("track", "carpet"))], 1.15)
        self.assertEqual(contacts[frozenset(("track", "table"))], 0.95)
        self.assertIn('contactMaterial "floor"', world)
        self.assertIn('contactMaterial "carpet"', world)
        self.assertEqual(proto.count('contactMaterial "track"'), 4)

    def test_carpet_patch_is_a_thin_surface_not_a_raised_block(self):
        world = (ROOT / "worlds" / "tulpar_demo.wbt").read_text(encoding="utf-8")
        match = re.search(
            r'Solid\s*\{(?P<body>.*?)name "carpet test patch"(?P<after_name>.*?)\n\}',
            world,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        body = match.group("body")
        after_name = match.group("after_name")
        height = re.search(r"translation -1\.2 1\.35 ([0-9.]+)", body)
        self.assertIsNotNone(height)
        self.assertEqual(float(height.group(1)), 0.001)
        self.assertIn("geometry Box", body)
        self.assertIn("size 2.4 1.55 0.002", body)
        self.assertIn("boundingObject Box", after_name)
        self.assertIn("size 2.4 1.55 0.002", after_name)


if __name__ == "__main__":
    unittest.main()
