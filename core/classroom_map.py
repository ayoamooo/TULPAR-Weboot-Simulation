"""Metric classroom map and collision-aware routing. All lengths are metres.

Furniture poses are read from Webots on the controller thread. A* uses a
padded circular footprint for the tracked chassis, including in-place turns.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
import math

Point = tuple[float, float]
STEP = 0.10
CLEARANCE = 0.37
ROWS = (0.65, -0.52, -1.69, -2.86)
BANKS = (-1.72, 1.72)
START = (1.21, 0.0)
FURNITURE = {
    "screen": ("CLASS_SCREEN", 0.33, 1.16),
    "board": ("CLASS_BOARD", 0.25, 0.67),
    "desk": ("CLASS_DESK", 0.45, 0.92),
    "shelf": ("CLASS_LIBRARY", 0.41, 0.60),
}
LABELS = {
    "screen": "presentation screen",
    "board": "teaching board",
    "desk": "teacher's desk",
    "shelf": "red bookshelf",
    "door": "door",
    "windows": "windows",
    "home": "starting point",
    "back": "back of the room",
    "centre": "centre aisle",
}
for n in range(1, 5):
    for side, name in (("L", "door"), ("R", "window")):
        key = f"{n}{side}"
        LABELS[key] = f"{name}-side desk in row {n}"
        FURNITURE[key] = (f"DESK_{key}", 0.31, 0.90)
        for j in (1, 2):
            FURNITURE[f"chair_{key}_{j}"] = (f"CHAIR_{key}_{j}", 0.25, 0.22)


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    dx: float
    dy: float

    def near(self, x, y, margin):
        return (
            max(0, abs(x - self.x) - self.dx) ** 2 + max(0, abs(y - self.y) - self.dy) ** 2
            < margin**2
        )


@dataclass(frozen=True)
class Place:
    stand: Point
    face: Point


CHAIR_STANDOFF = 0.82


def chair_approach(grid, start, target):
    """Sample the accessible rim of a seat, facing its live centre.

    Keep sonar clearance even after the last waypoint tolerance. Check the
    sight line separately so we never park across a desk from the chair.
    """
    centre = (target.x, target.y)
    if not all(math.isfinite(v) for v in (*start, *centre)):
        return []
    others = [r for r in grid.rects if r is not target]
    bearing = math.atan2(start[1] - target.y, start[0] - target.x)
    candidates = []
    for i in range(24):
        angle = bearing + math.tau * i / 24
        u, v = math.cos(angle), math.sin(angle)
        radius = abs(u) * target.dx + abs(v) * target.dy + CHAIR_STANDOFF
        goal = target.x + radius * u, target.y + radius * v
        if not grid.clear(goal, goal, CLEARANCE):
            continue
        if any(r.near(target.x + u * radius * j / 40, target.y + v * radius * j / 40, 0.08)
               for r in others for j in range(1, 41)):
            continue
        candidates.append((math.dist(start, goal), goal))
    best, length = [], math.inf
    for lower_bound, goal in sorted(candidates):
        if lower_bound >= length:
            break
        path = grid.route(start, goal)
        if path:
            cost = sum(math.dist(a, b) for a, b in zip([start, *path], path))
            if cost < length:
                best, length = path, cost
    return best


def landmarks(rects):
    places = {
        "home": Place(START, (4.12, 0)),
        # Keep the forward sonar (20.5 cm ahead of the centre) clear of
        # the rear wall even when arriving square-on at full braking range.
        "back": Place((-3.88, 0), (-4.7, 0)),
        "centre": Place((-1.2, 0), (4.12, 0)),
        "door": Place((1.6, -2.61), (1.6, -3.53)),
        "windows": Place((1.73, 2.50), (1.73, 3.56)),
    }
    offsets = {
        "screen": (-1.82, 0.0),
        "board": (-1.41, -0.18),
        "desk": (-1.03, 1.1),
        # The open face points along +X. The rear aisle only reveals a
        # solid end panel. Approach along the door-side aisle instead.
        "shelf": (1.47, -0.078),
    }
    for key, r in rects.items():
        if key not in LABELS:
            continue
        dx, dy = offsets.get(key, (0.0, -math.copysign(1.56, r.y)))
        places[key] = Place((r.x + dx, r.y + dy), (r.x, r.y))
    return places


def read_furniture(nodes):
    """Read one complete map. Never infer a clear path from a partial snapshot."""
    if nodes.keys() != FURNITURE.keys():
        return {}
    result = {}
    for key, node in nodes.items():
        if node is None:
            return {}
        try:
            position = node.getPosition()
            m = node.getOrientation()
        except ValueError:
            # Webots' Python binding indexes a native pointer. A removed
            # node can yield a null pointer instead of a coordinate vector.
            return {}
        if (position is None or len(position) != 3 or m is None or len(m) != 9
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*position, *m))):
            return {}
        # Only upright footprints are modelled. A zero or tilted basis could
        # shrink a real obstacle into a falsely clear gap.
        if (not math.isclose(m[8], 1, abs_tol=1e-4)
                or not math.isclose(math.hypot(m[0], m[1]), 1, abs_tol=1e-4)
                or not math.isclose(math.hypot(m[3], m[4]), 1, abs_tol=1e-4)
                or not math.isclose(m[0] * m[4] - m[1] * m[3], 1, abs_tol=1e-4)):
            return {}
        x, y, _ = position
        _, dx, dy = FURNITURE[key]
        # Axis-aligned envelope of a movable, rotated furniture item.
        result[key] = Rect(
            round(x, 3),
            round(y, 3),
            round(abs(m[0]) * dx + abs(m[1]) * dy, 3),
            round(abs(m[3]) * dx + abs(m[4]) * dy, 3),
        )
    return result


def relative_positions(places, xy, yaw, *, include_bearing=False):
    """Distance and bearing to each object, not to its parking point."""
    if not all(math.isfinite(v) for v in (*xy, yaw)):
        return {}
    result = {}
    for key, place in places.items():
        target = place.stand if key in {"home", "centre", "back"} else place.face
        dist = math.dist(xy, target)
        angle = math.atan2(target[1] - xy[1], target[0] - xy[0]) - yaw
        radians = math.atan2(math.sin(angle), math.cos(angle))
        bearing = math.degrees(radians)
        if dist < 0.12:
            direction = "here"
        elif abs(bearing) < 18:
            direction = "ahead"
        elif abs(bearing) > 162:
            direction = "behind"
        else:
            direction = (
                "behind and " if abs(bearing) > 108 else "ahead and " if abs(bearing) < 72 else ""
            )
            direction += "to my left" if bearing > 0 else "to my right"
        result[key] = (dist, direction, radians) if include_bearing else (dist, direction)
    return result


def in_room(x, y, margin):
    # Allow for the radiators, door handle, timber backdrop and skirting.
    return -4.65 + margin <= x <= 4.57 - margin and -3.38 + margin <= y <= 3.39 - margin


class Grid:
    def __init__(self, rects):
        self.rects = tuple(rects)
        self.blocked = set()
        for r in self.rects:
            w, h = r.dx + CLEARANCE, r.dy + CLEARANCE
            for i in range(math.floor((r.x - w) / STEP), math.ceil((r.x + w) / STEP) + 1):
                for j in range(math.floor((r.y - h) / STEP), math.ceil((r.y + h) / STEP) + 1):
                    if r.near(i * STEP, j * STEP, CLEARANCE):
                        self.blocked.add((i, j))

    def clear(self, a, b, margin=0.35):
        count = max(1, math.ceil(math.dist(a, b) / 0.03))
        x, y = a
        dx, dy = (b[0] - x) / count, (b[1] - y) / count
        nearby = [
            r
            for r in self.rects
            if min(x, b[0]) - margin - r.dx <= r.x <= max(x, b[0]) + margin + r.dx
            and min(y, b[1]) - margin - r.dy <= r.y <= max(y, b[1]) + margin + r.dy
        ]
        for _ in range(count + 1):
            if not in_room(x, y, margin) or any(r.near(x, y, margin) for r in nearby):
                return False
            x, y = x + dx, y + dy
        return True

    def route(self, start, goal):
        if not all(math.isfinite(v) for v in (*start, *goal)):
            return []
        if not self.clear(start, start, 0.32) or not self.clear(goal, goal):
            return []
        if self.clear(start, goal):
            return [goal]

        def free(i, j):
            return (i, j) not in self.blocked and in_room(i * STEP, j * STEP, CLEARANCE)

        def metres(node):
            return node[0] * STEP, node[1] * STEP

        def nearest(point, margin):
            x, y = (round(v / STEP) for v in point)
            candidates = [
                (i, j) for i in range(x - 2, x + 3) for j in range(y - 2, y + 3) if free(i, j)
            ]
            return next(
                (
                    v
                    for v in sorted(candidates, key=lambda v: math.dist(point, metres(v)))
                    if self.clear(point, metres(v), margin)
                ),
                None,
            )

        first, last = nearest(start, 0.32), nearest(goal, 0.35)
        if first is None or last is None:
            return []
        dist, parent = {first: 0.0}, {first: None}
        queue = [(0.0, 0.0, first)]
        while queue:
            _, cost, pos = heappop(queue)
            if cost != dist[pos]:
                continue
            if pos == last:
                break
            x, y = pos
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nxt = x + dx, y + dy
                if not free(*nxt) or (dx and dy and not (free(x + dx, y) and free(x, y + dy))):
                    continue
                alt = cost + math.hypot(dx, dy)
                if alt < dist.get(nxt, math.inf):
                    dist[nxt], parent[nxt] = alt, pos
                    heappush(queue, (alt + math.dist(nxt, last), alt, nxt))
        else:
            return []
        path = [goal]
        while last is not None:
            path.append(metres(last))
            last = parent[last]
        # Pull straight segments through the grid, preserving clearance at corners.
        route = []
        here = start
        while path:
            cut = next(
                (
                    i
                    for i, p in enumerate(path)
                    if self.clear(here, p, 0.35 if route or i != len(path) - 1 else 0.32)
                ),
                None,
            )
            if cut is None:
                return []
            here = path[cut]
            route.append(here)
            del path[cut:]
        return route


def steering(position, yaw, waypoint):
    dx, dy = waypoint[0] - position[0], waypoint[1] - position[1]
    angle = math.atan2(dy, dx) - yaw
    error = math.atan2(math.sin(angle), math.cos(angle))
    turn = max(-2.5, min(2.5, error * 4.6))
    speed = 0.0 if abs(error) > 0.27 else min(3.8, 0.68 + math.hypot(dx, dy) * 4.5)
    return speed - turn, speed + turn, error
