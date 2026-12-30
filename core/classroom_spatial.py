"""Ground relative furniture requests in the current scene, independent of motor control."""

from dataclasses import dataclass
import json
import math
import re

from core.classroom_map import CHAIR_STANDOFF, FURNITURE, Grid, chair_approach, landmarks
from core.classroom_plan import (
    ALIASES, NEGATIVE, REQUEST, TRAVEL, destination, direct_plan, named_places,
)
from core.dialogue import request_structured
from core.room_memory import place_name


@dataclass(frozen=True)
class SpatialRequest:
    verb: str
    chairs: bool
    farthest: bool
    anchor: str
    tail: tuple = ()
    description: str = ""


@dataclass(frozen=True)
class Match:
    key: str
    distance: float
    blocked: str = ""
    tied: bool = False


RANK = r"(?:nearest|closest|furthest|farthest)"
ITEM = r"(?:chair|seat|(?:student )?(?:desk|table)|one)"
PATH_RANK = re.compile(
    rf"(?:the |a )?(?:(?P<item>{ITEM}) (?:has|with|on|by) (?:the )?"
    rf"(?:shortest|least) (?:driv(?:ing|e) )?(?:route|path|distance)"
    rf"|(?:easiest|closest accessible) (?P<noun>{ITEM}) to reach)(?: from (?:here|you))?"
)
RELATION = re.compile(
    rf"(?:(?P<item>{ITEM}) (?:(?:which|that) )?(?:is |sits |stands )?(?:the )?(?P<rank>{RANK})"
    rf"|(?P<first>{RANK}) (?P<noun>{ITEM})) (?:away )?(?:(?:to|from|by) )?(?P<ref>.+)"
)
QUESTION = re.compile(
    r"(?:(?:tell me |show me |find |identify )?(?:which|what|where|where's|what's|how far)"
    r"(?: away)?(?: is| are you from)? |(?:tell me |find |identify )?)"
)
ORIENT = re.compile(r"(?:look at|face|turn (?:to face|to|towards?)|focus on) ")
UNCLEAR = "Which chair or student desk do you mean? Name one landmark to compare distances."


CORRECTION = re.compile(r"^(?:actually|i meant|i mean|no|on second thought|change of plans) ")
LECTURER = re.compile(r"\b(?:teacher|teachers|professor|lecturer|instructor|lectern)\b")


def spatial_candidate(phrase):
    # Preserve the original robot-relative selector, including 'nearest chair to you'.
    if PATH_RANK.search(phrase):
        return True
    return (re.search(rf"\b{RANK}\b", phrase) and re.search(rf"\b{ITEM}\b", phrase)
            and not re.search(rf"\b{RANK} {ITEM}(?: to (?:you|me|us))?(?:$| and | then | please$)", phrase))


def parse_spatial(phrase, previous, active_verb=None):
    """Consume the whole request. Never turn a landmark or an unsupported tail into a goal."""
    correcting = CORRECTION.match(phrase)
    phrase = phrase[correcting.end():] if correcting else phrase
    phrase = REQUEST.sub("", phrase).removesuffix(" please").removesuffix(" instead")
    parts = re.split(r" (?:and then|and|then|after that) ", phrase, maxsplit=1)
    body = parts[0]
    if NEGATIVE.search(phrase) or re.search(r"\b(?:or|except|either|cancel|pause|stop|rather than)\b", phrase):
        return None
    if turn := ORIENT.match(body):
        verb, body = "face", body[turn.end():]
    elif travel := TRAVEL.match(body):
        verb = "go"
        body = re.sub(r"^(?:(?:over|up|closer) )?(?:(?:to|towards?|by|beside|next to|near) )?",
                      "", body[travel.end():].strip())
    else:
        question = QUESTION.match(body)
        verb = active_verb if active_verb and correcting and not question.end() else "locate"
        body = body[question.end():]
        if verb == "locate":
            body = re.sub(r" from (?:you|here)$", "", body)
    path_choice = PATH_RANK.fullmatch(body)
    match = path_choice or RELATION.fullmatch(re.sub(r"^(?:the |a |that )", "", body))
    if not match:
        return None
    tail = ()
    if len(parts) > 1:
        extra = direct_plan(parts[1])
        if (verb == "locate" or not extra or not 1 <= len(extra.steps) <= 4
                or any(not s.startswith(("wave", "nod", "shake", "show_", "look_")) for s in extra.steps)):
            return None
        tail = extra.steps
    noun = match["item"] or match["noun"]
    if noun == "one" and not (previous and (previous.startswith("chair_") or previous[0].isdigit())):
        return None
    chairs = previous.startswith("chair_") if noun == "one" else noun in {"chair", "seat"}
    if path_choice:
        return SpatialRequest(verb, chairs, False, "route", tail)
    far = (match["rank"] or match["first"]) in {"furthest", "farthest"}
    ref = match["ref"]
    anchor = destination(ref, previous)
    if anchor == "desk" and not LECTURER.search(ref) and ref not in {"it", "that one", "there"}:
        return None
    if anchor in ALIASES or anchor in FURNITURE or (anchor == "focus" and previous == "focus"):
        return SpatialRequest(verb, chairs, far, anchor, tail)
    # Only a descriptive landmark may reach the model. It cannot choose an
    # action, a seat, a coordinate, an extra clause or the direction of ranking.
    if (len(ref) > 120 or len(named_places(ref, ALIASES)) > 1 or TRAVEL.search(ref)
            or re.search(r"\b(?:it|there|one|other|row|chairs?|seats?|students?|before|after|instead)\b", ref)
            or not re.search(r"\b(?:where|used for|used to|for|that|place|spot|area)\b", ref)):
        return None
    return SpatialRequest(verb, chairs, far, "", tail, ref)


ANCHORS = ("board", "shelf", "desk", "screen", "door", "windows")


def infer_anchor(description):
    # A closed list nudges a small model to substitute a known place for
    # missing fixtures. Ask for an independent noun before checking the map.
    schema = {
        "type": "object", "properties": {"noun": {"type": "string"}},
        "required": ["noun"], "additionalProperties": False,
    }
    messages = [
        {"role": "system", "content": (
            "Identify the school fixture or item of furniture that serves the described purpose. "
            "Give only its common English name in one or two words, no articles. "
            "Use the name of furniture, fixture or equipment, never a room name. "
            "If unclear, answer unknown."
        )},
        {"role": "user", "content": "What is the object at this location? " + description + "."},
    ]
    try:
        data = json.loads(request_structured(messages, schema, limit=32))
        if not isinstance(data, dict) or set(data) != {"noun"} or not isinstance(data["noun"], str):
            return None
        noun = data["noun"].lower().strip().removeprefix("the ")
        named = named_places(description, ALIASES)
        for key in ANCHORS:
            if noun not in ALIASES[key] or (named and named != (key,)):
                continue
            if key == "desk" and not LECTURER.search(description):
                return None
            return key
    except (TypeError, ValueError):
        pass
    return None


def shortest_approach(chairs, rects, xy, *, obstacles=()):
    """Compare actual drive distances to safe parking points, including detours.

    Chair centres cannot be driven to. Use a lower bound on distance to
    the seat's approach ring to skip provably more expensive route searches.
    """
    if not all(math.isfinite(v) for v in xy) or any(
            not all(math.isfinite(v) for v in (r.x, r.y, r.dx, r.dy))
            for r in (*rects.values(), *obstacles)):
        return None
    grid = Grid([*rects.values(), *obstacles])
    places = landmarks(rects)
    ranked = []
    for key, r in rects.items():
        if chairs and key.startswith("chair_"):
            floor = math.dist(xy, (r.x, r.y)) - math.hypot(r.dx, r.dy) - CHAIR_STANDOFF
        elif not chairs and key[0].isdigit() and key in places:
            floor = math.dist(xy, places[key].stand)
        else:
            continue
        ranked.append((max(0.0, floor), key))
    candidates = []
    best = math.inf
    for bound, key in sorted(ranked):
        if bound > best + 0.05:
            break
        path = chair_approach(grid, xy, rects[key]) if chairs else grid.route(xy, places[key].stand)
        if not path:
            continue
        distance = sum(math.dist(a, b) for a, b in zip([xy, *path], path))
        if math.isfinite(distance):
            candidates.append((distance, key))
            best = min(best, distance)
    if not candidates:
        return None
    candidates.sort()
    distance, key = candidates[0]
    return Match(key, distance, tied=len(candidates) > 1 and candidates[1][0] - distance < 0.05)


def rank_furniture(request, rects, xy, *, obstacles=()):
    """Rank by centre distance. A route can affect the offer, never the factual answer."""
    if request.anchor == "route":
        return shortest_approach(request.chairs, rects, xy, obstacles=obstacles)
    places = landmarks(rects)
    anchor = request.anchor
    if anchor == "robot":
        point = xy
    elif anchor in rects:
        point = (rects[anchor].x, rects[anchor].y)
    elif anchor in places:
        point = places[anchor].stand if anchor in {"home", "centre", "back"} else places[anchor].face
    else:
        return None
    if not all(math.isfinite(v) for v in (*xy, *point)) or any(
        not all(math.isfinite(v) for v in (r.x, r.y, r.dx, r.dy)) for r in rects.values()
    ):
        return None
    ranked = []
    for key, r in rects.items():
        if key == anchor or not (key.startswith("chair_") if request.chairs else key[0].isdigit()):
            continue
        distance = math.dist(point, (r.x, r.y))
        ranked.append((-distance if request.farthest else distance, math.dist(xy, (r.x, r.y)), key))
    ranked.sort()
    grid = Grid([*rects.values(), *obstacles]) if request.verb == "go" else None
    for index, (score, _, key) in enumerate(ranked):
        if grid and not (chair_approach(grid, xy, rects[key]) if request.chairs
                         else grid.route(xy, places[key].stand)):
            continue
        tied = any(other != key and abs(value - score) < .001 for value, _, other in ranked)
        return Match(key, abs(score), ranked[0][2] if index else "", tied)
    return None


def spatial_label(key):
    """Distinguish both seats at a desk by their original room assignment."""
    if not key.startswith("chair_"):
        return place_name(key)
    _, desk, seat = key.split("_")
    inner = (desk[1] == "L") == (seat == "2")
    side = "door" if desk[1] == "L" else "window"
    seat = "aisle" if inner else "outer"
    return f"{seat} chair in row {desk[0]} on the {side} side"
