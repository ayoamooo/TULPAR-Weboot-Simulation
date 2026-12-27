"""Bounded classroom itineraries. Only explicitly flexible stops may change order."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import math
import re

from core.classroom_map import Grid, LABELS, Place, landmarks
from core.classroom_plan import ALIASES, NEGATIVE, REQUEST, TRAVEL, clean, describe_steps, destination, single
from core.room_memory import place_name


@dataclass(frozen=True)
class Tour:
    flexible: bool
    origin: Place | None = None
    deferred: frozenset[str] = frozenset()


ORDER = re.compile(
    r"\b(?:in (?:any|either|whatever|the best|the shortest|the most efficient) order|"
    r"using the shortest route|by the shortest route|in whichever order is shortest)\b"
)
BACK = re.compile(
    r"(?:come back|go back|return)(?: here| to (?:me|us|the starting point|where (?:we|you) started))?"
)
SKIP = re.compile(r"(?:please )?skip (?:this|the current) (?:stop|destination|one)(?: please)?")
CANCEL = re.compile(r"(?:please )?(?:cancel|abort|forget|drop) (?:this|the|that|my) (?:tour|route|task|trip|plan|assignment)")
PROGRESS = re.compile(r"(?:what(?:'s| is) (?:next|left)(?: on (?:the|your) (?:route|list))?|"
                      r"where (?:are you going|will you go) next|which stops (?:are left|remain))")
CHANGE = re.compile(r"^(?:actually|on second thought|change of plans|scratch that|i meant|i mean|no)(?: and| then)? ")


def split_landmarks(part):
    """Vosk omits commas. Accept only a full list of exact, article-delimited names."""
    names = re.split(r" (?=the )", part)
    if len(names) < 2:
        return [part]
    # Try every article boundary, since 'back of the room' itself contains one.
    for i in range(1, len(names)):
        head = " ".join(names[:i])
        key = destination(head)
        if key not in ALIASES:
            step = single(head, None)
            if not step or not step.startswith("go_") or step[3:] not in ALIASES:
                continue
        rest = " ".join(names[i:])
        if destination(rest) in ALIASES:
            return [head, rest]
        tail = split_landmarks(rest)
        if len(tail) > 1:
            return [head, *tail]
    return [part]


def parse_tour(text):
    """Return (steps, policy), () for an incomplete tour and None for other tasks."""
    phrase = clean(re.sub(r",(?!\s*(?:and|then|after that)\b)", " and ", text, flags=re.I))
    # Punctuation after a request prefix is not a waypoint.
    phrase = re.sub(r"^(please|actually|now|okay|no|change of plans) and ", r"\1 ", phrase)
    body = REQUEST.sub("", CHANGE.sub("", phrase)).removesuffix(" please").removesuffix(" instead")
    if not TRAVEL.match(body) or re.search(r'["“”‘]|(?:^|\s)\'', text):
        return None
    if re.search(r"\b(?:read|inspect|explain|check|observe|describe|see|teach|report|look at|or|rather than|instead of)\b", body):
        return None
    flexible = bool(ORDER.search(body))
    body = " ".join(ORDER.sub("", body).split())
    if len(body) > 500:
        return ()
    clauses = re.split(r" (?:and then|and|then|after that) ", body)
    parts = [part for clause in clauses for part in split_landmarks(clause)]
    returning = bool(BACK.fullmatch(parts[-1]))
    if returning:
        if len(parts) == 1:
            return None  # Plain "come back" belongs to the existing return/lesson logic.
        parts.pop()
    # Keep ordinary single-destination, camera and relative-seat requests on their own paths.
    if not returning and not flexible and not any(
        destination(part.removeprefix("to ")) or TRAVEL.match(part) for part in parts[1:]
    ):
        return None
    if any(BACK.fullmatch(part) for part in parts) or NEGATIVE.search(body):
        return ()
    each = None
    if match := re.fullmatch(r"(.+) at (?:each|every) (?:stop|destination|place)", parts[-1]):
        each = single(match[1], None)
        if not each or not each.startswith(("wave", "nod", "shake", "show_", "look_")):
            return ()
        parts.pop()
    if re.search(r"\b(?:except|unless|cancel|stop|pause|before)\b", " ".join(parts)):
        return ()
    steps = []
    stops = []
    for i, part in enumerate(parts):
        step = single(part, None)
        if not step and i:
            key = destination(re.sub(r"^(?:to |over to )", "", part))
            if key in LABELS:
                step = "go_" + key
        if not step:
            return ()
        if step.startswith("go_") and step[3:] in LABELS:
            stops.append(step[3:])
        elif not stops or not step.startswith(("wave", "nod", "shake", "show_", "look_")):
            # Preserve existing multi-skill plans that only turn towards another landmark.
            return None if not flexible and not returning and step.startswith("face_") else ()
        steps.append(step)
        if each and step.startswith("go_"):
            steps.append(each)
    if (not 1 <= len(stops) <= 4 or len(steps) > 8
            or (flexible and (len(stops) < 2 or len(set(stops)) != len(stops)))):
        return ()
    if returning:
        steps.append("return_origin")
    return tuple(steps), Tour(flexible)


def stop_groups(steps):
    groups = []
    for step in steps:
        if step == "return_origin":
            break
        if step.startswith("go_"):
            groups.append([step])
        else:
            groups[-1].append(step)
    return groups


def flexible_prompt(steps):
    groups = stop_groups(steps)
    gestures = [group[1:] for group in groups]
    common = all(actions == gestures[0] for actions in gestures)
    visits = []
    for group in groups:
        location = "the " + place_name(group[0][3:])
        if not common and group[1:]:
            location += " and " + describe_steps(group[1:]) + " there"
        visits.append(location)
    prompt = "Should I visit " + ", ".join(visits[:-1]) + " and " + visits[-1] + " in any order"
    if common and gestures[0]:
        prompt += ", " + describe_steps(gestures[0]) + " at each stop"
    return prompt + (" and come back here" if steps[-1] == "return_origin" else "") + "?"


def best_order(steps, rects, xy, origin, *, avoid=frozenset(), obstacles=()):
    """Score actual collision-free paths between parking points, including the return.

    A blocked stop stays in the queue after reachable ones so it can be retried
    when the map changes. Gestures travel with their own destination.
    """
    groups = stop_groups(steps)
    returning = steps[-1] == "return_origin"
    if not 1 <= len(groups) <= 4 or not all(math.isfinite(v) for v in xy):
        return ()
    if any(not all(math.isfinite(v) for v in (r.x, r.y, r.dx, r.dy)) for r in rects.values()):
        return ()
    places = landmarks(rects)
    if any(group[0][3:] not in places for group in groups):
        return ()
    points = [places[group[0][3:]].stand for group in groups]
    grid = Grid([*rects.values(), *obstacles])

    @lru_cache(maxsize=None)
    def length(a, b):
        path = grid.route(a, b)
        if not path:
            return math.inf
        return sum(math.dist(u, v) for u, v in zip([a, *path], path))

    def score(order):
        here, total = xy, 0.0
        for i, index in enumerate(order):
            cost = length(here, points[index])
            if not math.isfinite(cost) or (i == 0 and groups[index][0] in avoid):
                return len(order) - i, total
            total += cost
            here = points[index]
        if returning:
            total += length(here, origin.stand)
        return 0, total

    order = min(permutations(range(len(groups))), key=score)
    blocked, distance = score(order)
    if blocked == len(groups) or not math.isfinite(distance):
        return ()
    result = tuple(step for i in order for step in groups[i])
    return result + (("return_origin",) if returning else ())
