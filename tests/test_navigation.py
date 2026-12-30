import math
import unittest

from core.navigation import approach_command
from core.scene_targets import approach_standoff_distance


class NavigationTests(unittest.TestCase):
    def test_standoff_clears_bench_footprint_and_front_sonar_on_short_axis(self):
        distance = approach_standoff_distance("scene-bench", (0.0, 0.0), (0.0, 2.0))
        self.assertAlmostEqual(distance, 1.03)

    def test_standoff_projects_bench_footprint_on_long_axis(self):
        distance = approach_standoff_distance("scene-bench", (0.0, 0.0), (2.0, 0.0))
        self.assertAlmostEqual(distance, 1.43)

    def test_standoff_uses_registered_target_geometry(self):
        plant = approach_standoff_distance("scene-plant", (0.0, 0.0), (0.0, 2.0))
        marker = approach_standoff_distance("target-A", (0.0, 0.0), (2.0, 0.0))
        self.assertAlmostEqual(plant, 1.035)
        self.assertAlmostEqual(marker, 0.955)

    def test_ground_plane_uses_x_and_y(self):
        command = approach_command((0.0, 0.0), 0.0, (2.0, 0.0))
        self.assertFalse(command.arrived)
        self.assertGreater(command.left, 0.0)
        self.assertEqual(command.left, command.right)

    def test_turns_toward_positive_y_target(self):
        command = approach_command((0.0, 0.0), 0.0, (0.0, 2.0))
        self.assertLess(command.left, 0.0)
        self.assertGreater(command.right, 0.0)

    def test_stops_at_approach_distance(self):
        command = approach_command((0.0, 0.0), math.pi, (0.55, 0.0))
        self.assertTrue(command.arrived)
        self.assertEqual((command.left, command.right), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
