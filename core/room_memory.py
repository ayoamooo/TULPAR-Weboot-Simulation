"""Session-only observations of registered Webots furniture, independent of camera labels."""

import math
import re
from collections import deque
from dataclasses import dataclass

from core.classroom_map import LABELS, Point


def place_name(key):
    if key == "origin":
        return "departure point"
    if key.startswith("chair_"):
        return "chair from the " + LABELS[key.split("_")[1]]
    return LABELS[key]


def region(point, rects):
    x, y = point
    if abs(y) < 0.78 and -3.5 < x < 1.35:
        return "in the centre aisle"
    if x < -3.5:
        return "at the back of the room"
    candidates = [
        (math.hypot(x - r.x, y - r.y), key)
        for key, r in rects.items()
        if key in LABELS and math.hypot(x - r.x, y - r.y) > 0.01
    ]
    if candidates:
        distance, key = min(candidates)
        if distance < 1.22:
            return "by the " + LABELS[key]
    return "on the window side" if y > 0 else "on the door side"


@dataclass(frozen=True)
class Change:
    key: str
    before: Point
    after: Point
    origin: str
    location: str
    time: float

    @property
    def distance(self):
        return math.dist(self.before, self.after)

    def describe(self):
        return f"The {place_name(self.key)} moved {self.distance:.1f} metres. It's now {self.location}."


@dataclass(frozen=True)
class Observation:
    """Only a delivered caption and its provenance. No raw frame or command."""
    target: str
    captured: float
    reported: float
    description: str
    position: Point

    def describe(self, now, rect):
        moved = math.dist(self.position, (rect.x, rect.y)) >= .12
        warning = " Its mapped position has since changed." if moved else ""
        age = int(now - self.captured)
        return (f"At the {place_name(self.target)}, {age} seconds ago, "
                f"the camera showed this. {self.description}" + warning)


class RoomMemory:
    def __init__(self, rects):
        self.stable = dict(rects)
        self.pending = {}
        self.changes = deque(maxlen=12)
        self.focus = None
        self.observations = {}

    def record(self, observation):
        # Insertion order is the order of the last completed visit per object.
        self.observations.pop(observation.target, None)
        self.observations[observation.target] = observation

    def expire(self, now):
        for key, entry in tuple(self.observations.items()):
            if not 0 <= now - entry.reported <= 180:
                del self.observations[key]

    def recall(self, now, targets=(), *, previous=False, pair=False, first=False):
        self.expire(now)
        recent = tuple(self.observations.values())
        if targets:
            if len(targets) > 2 or any(key not in self.observations for key in targets):
                return ()
            return tuple(self.observations[key] for key in targets)
        if first:
            return recent[:1]
        if pair or previous:
            if len(recent) < 2:
                return ()
            return recent[-2:] if pair else recent[-2:-1]
        return recent[-1:]

    def observe(self, rects, now):
        # Compare against a stable baseline, not the previous frame: small
        # increments during a slow drag must add up to a single displacement.
        if not self.stable:
            # A missing first frame cannot establish a displacement.
            self.stable.update(rects)
            return
        updates = {}
        for key, r in rects.items():
            base = self.stable[key]
            start, end = (base.x, base.y), (r.x, r.y)
            if not all(math.isfinite(v) for v in end) or math.dist(start, end) < 0.12:
                self.pending.pop(key, None)
                continue
            last, since = self.pending.get(key, (None, now))
            if last is None or math.dist(end, last) > 0.025:
                self.pending[key] = end, now
                continue
            if now - since < 0.50:
                continue
            event = Change(key, start, end, region(start, self.stable), region(end, rects), now)
            self.changes.append(event)
            updates[key] = r
            self.pending.pop(key)
        # Let simultaneous changes share the same pre-change scene.
        self.stable.update(updates)

    def last_change(self, chairs_only=False):
        return next((e for e in reversed(self.changes)
                     if not chairs_only or e.key.startswith("chair_")), None)

    def answer(self, phrase):
        if re.fullmatch(
            r"(?:where (?:was it|was the chair|did it use to be|was it before)|where did it move from)",
            phrase,
        ):
            event = self.focus or (self.changes[-1] if self.changes else None)
            return (
                "It was " + event.origin + "."
                if event
                else "I don't have an earlier position for that."
            )
        if phrase in {"how far did it move", "how much did it move"} and self.focus:
            return f"About {self.focus.distance:.1f} metres between the two positions."
        if not re.fullmatch(
            r"(?:(?:can you |could you )?(?:tell me |check |notice ))?"
            r"(?:(?:did|has) (?:someone|anybody|anyone|somebody) (?:move|rearrange|moved|rearranged) (?:the )?(?:chairs|furniture|desks)|"
            r"what (?:has )?(?:changed|moved)|what's (?:changed|different)|what is different|"
            r"(?:did|has) (?:anything|something|a chair|the chair) (?:move|change|moved|changed)|"
            r"(?:did you|do you) (?:notice|see) (?:any changes|anything different))"
            r"(?: in (?:the |this )?(?:classroom|room)| since last time| around you)?",
            phrase,
        ):
            return None
        events = [e for e in self.changes if ("chair" not in phrase or e.key.startswith("chair_"))
                  and ("desk" not in phrase or e.key == "desk" or e.key[0].isdigit())]
        if not events:
            return (
                "Something is still moving on the map."
                if self.pending
                else "I haven't detected a position change in the mapped furniture."
            )
        self.focus = events[-1]
        return self.focus.describe()
