"""Geometry and device contracts independent of the robot's visual styling."""

import math
import re
import unittest
from pathlib import Path

from core.gestures import GestureMotion
from core.head_motion import HeadMotion

PROTOS = Path(__file__).resolve().parents[1] / "protos"


def check_obj(path):
    vertices = []
    counts = {"v": 0, "vt": 0, "vn": 0}
    faces = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        kind, *values = fields
        location = f"{path.name}:{line_number}"
        if kind in counts:
            if not values or not all(math.isfinite(float(v)) for v in values):
                raise ValueError(f"{location}: invalid {kind}")
            if kind == "v":
                if len(values) < 3:
                    raise ValueError(f"{location}: incomplete vertex")
                vertices.append(tuple(map(float, values[:3])))
            counts[kind] += 1
        elif kind == "f":
            points = []
            for value in values:
                parts = value.split("/")
                if len(parts) > 3 or not parts[0]:
                    raise ValueError(f"{location}: invalid face reference {value}")
                for slot, index in enumerate(parts):
                    if not index:
                        continue
                    number = int(index)
                    count = counts[("v", "vt", "vn")[slot]]
                    if number == 0 or not -count <= number <= count:
                        raise ValueError(f"{location}: index out of range {value}")
                    if slot == 0:
                        points.append(vertices[number - 1 if number > 0 else number])
            if len(points) < 3 or len(set(points)) != len(points):
                raise ValueError(f"{location}: repeated or insufficient vertices")
            # Newell's area vector works for triangles and polygon faces.
            area = [0.0, 0.0, 0.0]
            for a, b in zip(points, points[1:] + points[:1]):
                for axis in range(3):
                    j, k = (axis + 1) % 3, (axis + 2) % 3
                    area[axis] += (a[j] - b[j]) * (a[k] + b[k])
            if not any(area):
                raise ValueError(f"{location}: zero-area face")
            faces += 1
    if not vertices or not faces:
        raise ValueError(f"{path.name}: empty mesh")


class VisualContractTests(unittest.TestCase):
    def test_local_assets_and_mesh_integrity(self):
        meshes = set()
        for proto in PROTOS.glob("*.proto"):
            source = proto.read_text(encoding="utf-8")
            for name in re.findall(r'"([^"\n]+\.(?:obj|proto))"', source, re.I):
                asset = proto.parent / name
                with self.subTest(proto=proto.name, asset=name):
                    self.assertTrue(asset.is_file())
                if asset.suffix.lower() == ".obj" and asset.is_file():
                    meshes.add(asset)
        self.assertTrue(meshes, "No referenced meshes found")
        for mesh in sorted(meshes):
            with self.subTest(mesh=mesh.name):
                check_obj(mesh)

    def test_articulation_and_physical_camera_remain(self):
        source = (PROTOS / "TULPAR.proto").read_text(encoding="utf-8")
        source = re.sub(r"#[^\n]*", "", source)
        for name in ("left shoulder", "right shoulder", "left wrist", "right wrist",
                     "neck yaw", "neck pitch"):
            with self.subTest(motor=name):
                self.assertRegex(source, rf'RotationalMotor\s*\{{\s*name\s+"{name}"')
        self.assertRegex(source, r'Camera\s*\{[^}]*\bname\s+"robot camera"')

    def test_joint_velocity_caps_stay_within_motor_limits(self):
        source = (PROTOS / "TULPAR.proto").read_text(encoding="utf-8")
        limits = {}
        for name, speed in re.findall(
            r'RotationalMotor\s*\{[^}]*name\s+"([^"]+)"[^}]*maxVelocity\s+([0-9.]+)',
            source,
        ):
            limits[name] = float(speed)
        for name in ("left shoulder", "right shoulder", "left wrist", "right wrist",
                     "neck yaw", "neck pitch"):
            self.assertIn(name, limits)
        self.assertLessEqual(GestureMotion.MAX_SPEED, limits["left shoulder"])
        self.assertLessEqual(GestureMotion.WRIST_SPEED, limits["left wrist"])
        self.assertLessEqual(HeadMotion.SPEEDS[0], limits["neck yaw"])
        self.assertLessEqual(HeadMotion.SPEEDS[1], limits["neck pitch"])


if __name__ == "__main__":
    unittest.main()
