"""Bounded classroom itineraries. Only explicitly flexible stops may change order."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations
import math
import re

from core.classroom_map import Grid, LABELS, Place, chair_approach, landmarks
from core.classroom_spatial import (
    ITEM, RANK, SpatialRequest, infer_anchor, parse_spatial, rank_furniture, spatial_candidate, spatial_label,
)
from core.classroom_plan import ALIASES, NEGATIVE, REQUEST, TRAVEL, clean, describe_steps, destination, single


@dataclass(frozen=True)
class Tour:
    flexible: bool
    origin: Place | None = None
    deferred: frozenset[str] = frozenset()
    references: tuple[tuple[int, SpatialRequest], ...] = ()
    alternatives: tuple[str, ...] = ()

    def resolve_descriptions(self):
        """Worker side: infer only the names of missing anchors, never robot actions."""
        resolved = []
        for index, ref in self.references:
            if ref.description:
                anchor = infer_anchor(ref.description)
                if not anchor:
                    return None
                ref = replace(ref, anchor=anchor, description="")
            resolved.append((index, ref))
        return replace(self, references=tuple(resolved))

    def bind(self, steps, rects, xy):
        """Controller side: bind all visits against one snapshot or decline the whole trip."""
        bound = list(steps)
        alternatives = []
        for index, ref in self.references:
            if ref.anchor == "focus":
                previous = next(s[3:] for s in reversed(bound[:index]) if s.startswith("go_"))
                ref = replace(ref, anchor=previous)
            match = rank_furniture(ref, rects, xy)
            if not match:
                return None
            bound[index] = "go_" + match.key
            if match.blocked:
                alternatives.append(match.blocked)
        visits = [s for s in bound if s.startswith("go_")]
        if self.flexible and len(set(visits)) != len(visits):
            return None
        return tuple(bound), replace(self, alternatives=tuple(alternatives))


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
    # ASR can put a comma between a noun and its distance qualifier.
    grouped = re.sub(rf"\b({ITEM}),\s*(?={RANK}\b)", r"\1 ", text, flags=re.I)
    phrase = clean(re.sub(r",(?!\s*(?:and|then|after that)\b)", " and ", grouped, flags=re.I))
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
    # A relative stop can be a bare noun after the first travel verb.
    if not returning and not flexible and not any(
        destination(part.removeprefix("to ")) or TRAVEL.match(part) or spatial_candidate(part)
        for part in parts[1:]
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
    references = []
    for i, part in enumerate(parts):
        if spatial_candidate(part):
            clause = part if TRAVEL.match(part) else "go to " + part.removeprefix("to ")
            ref = parse_spatial(clause, "focus" if stops else None)
            if not ref or ref.verb != "go" or ref.tail:
                return ()
            references.append((len(steps), ref))
            step = f"go_relative_{i}"
        else:
            step = single(part, None)
        if not step and i:
            key = destination(re.sub(r"^(?:to |over to )", "", part))
            if key in LABELS:
                step = "go_" + key
        if not step:
            return ()
        if step.startswith("go_") and (step[3:] in LABELS or step.startswith("go_relative_")):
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
    return tuple(steps), Tour(flexible, references=tuple(references))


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


def tour_prompt(steps, tour):
    groups = stop_groups(steps)
    gestures = [group[1:] for group in groups]
    common = tour.flexible and all(actions == gestures[0] for actions in gestures)
    visits = []
    for group in groups:
        location = "the " + spatial_label(group[0][3:])
        if not common and group[1:]:
            location += " and " + describe_steps(group[1:]) + " there"
        visits.append(location)
    if tour.flexible:
        prompt = "Should I visit " + ", ".join(visits[:-1]) + " and " + visits[-1] + " in any order"
    else:
        prompt = "Should I visit " + ", then ".join(visits)
    if tour.alternatives:
        blocked = " and the ".join(spatial_label(key) for key in tour.alternatives)
        prompt = "I can't reach the " + blocked + ". As an alternative, " + prompt[0].lower() + prompt[1:]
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
    keys = [group[0][3:] for group in groups]
    if any(key not in places and not (key.startswith("chair_") and key in rects) for key in keys):
        return ()
    grid = Grid([*rects.values(), *obstacles])

    @lru_cache(maxsize=None)
    def leg(start, key):
        if key.startswith("chair_"):
            path = chair_approach(grid, start, rects[key])
        else:
            goal = origin.stand if key == "origin" else places[key].stand
            path = grid.route(start, goal)
        if not path:
            return math.inf, start
        return sum(math.dist(u, v) for u, v in zip([start, *path], path)), path[-1]

    def score(order):
        here, total = xy, 0.0
        for i, index in enumerate(order):
            cost, here = leg(here, keys[index])
            if not math.isfinite(cost) or (i == 0 and groups[index][0] in avoid):
                return len(order) - i, total
            total += cost
        if returning:
            total += leg(here, "origin")[0]
        return 0, total

    order = min(permutations(range(len(groups))), key=score)
    blocked, distance = score(order)
    if blocked == len(groups) or not math.isfinite(distance):
        return ()
    result = tuple(step for i in order for step in groups[i])
    return result + (("return_origin",) if returning else ())
