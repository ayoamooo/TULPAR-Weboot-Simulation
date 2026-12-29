"""The Webots shells, their offline counterpart and camera exit pupils agree."""
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import build_shells


ROOT = Path(__file__).resolve().parents[1]


class ShellTests(unittest.TestCase):
    def test_generated_meshes_are_closed_and_the_replay_uses_the_same_profiles(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_shells, "DEST", Path(tmp)), \
                patch.object(build_shells, "PROFILES", {}):
            for generate in (build_shells.head, build_shells.body, build_shells.arms, build_shells.chassis):
                generate()
            page = (ROOT / "core/instruments.html").read_text(encoding="utf8")
            embedded = json.loads(page.split("const profiles=", 1)[1].split(";", 1)[0])
            self.assertEqual(json.loads(json.dumps(build_shells.PROFILES)), embedded)
            for path in Path(tmp).glob("*.proto"):
                text = path.read_text(encoding="ascii")
                self.assertEqual(text, (ROOT / "protos" / path.name).read_text(encoding="ascii"))
                self.assertNotIn("solid FALSE", text)
            for name in embedded:
                path = ROOT / "protos" / ("tulpar-" + name + ".obj")
                edges = set()
                for row in path.read_text(encoding="ascii").splitlines():
                    if row.startswith("vn "):
                        self.assertAlmostEqual(math.hypot(*map(float, row.split()[1:])), 1., places=5)
                    if row.startswith("f "):
                        face = [int(v.split("//")[0]) for v in row.split()[1:]]
                        for a, b in zip(face, face[1:]+face[:1]):
                            self.assertNotIn((a, b), edges, name)
                            edges.add((a, b))
                self.assertTrue(edges)
                self.assertTrue(all((b, a) in edges for a, b in edges), name)

    def test_vent_polygons_face_outwards_on_each_link(self):
        count = 0
        for path in (ROOT / "protos").glob("Tulpar*.proto"):
            text = path.read_text(encoding="ascii")
            for points, faces in re.findall(r"Coordinate \{ point \[ (.*?) \] \} coordIndex \[ (.*?) \]", text):
                xyz = [tuple(map(float, p.split())) for p in points.split(",")]
                for face in faces.split("-1"):
                    if not face.strip():
                        continue
                    a, b, c = [xyz[int(i)] for i in face.split()[:3]]
                    outward = build_shells.cross(build_shells.sub(b, a), build_shells.sub(c, a))
                    self.assertGreater(sum(x*y for x, y in zip(a, outward)), 0, path.name)
                    count += 1
        self.assertGreater(count, 20)

    def test_camera_and_display_are_in_front_of_their_bezels(self):
        robot = (ROOT / "protos/TULPAR.proto").read_text(encoding="ascii")
        x = float(re.search(r"Camera \{ translation (\S+) ", robot)[1])
        head = (ROOT / "protos/TulparHead.proto").read_text(encoding="ascii")
        for row in head.splitlines():
            if "Cylinder {" in row:
                size = float(re.search(r"height (\S+)", row)[1])
                if "rotation 0 1 0" in previous:
                    centre = float(re.search(r"translation (\S+)", previous)[1])
                    self.assertLess(centre + size / 2, x)
            previous = row
        for name, limit in (("camera", x), ("visor", .122), ("glass-lip", .122),
                            ("range", .205), ("bumper", .215), ("arm-palm", .205)):
            obj = (ROOT / "protos" / f"tulpar-{name}.obj").read_text(encoding="ascii")
            self.assertLess(max(float(row.split()[1]) for row in obj.splitlines()
                                if row.startswith("v ")), limit, name)
