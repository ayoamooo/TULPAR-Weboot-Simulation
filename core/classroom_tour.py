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
from core.task_order import RELATION, temporal_steps


@dataclass(frozen=True)
class VisitEdit:
    source: str
    target: str | None
    placement: str = "replace"


@dataclass(frozen=True)
class Tour:
    flexible: bool
    origin: Place | None = None
    deferred: frozenset[str] = frozenset()
    references: tuple[tuple[int, SpatialRequest], ...] = ()
    alternatives: tuple[str, ...] = ()

    def amend(self, steps, edit):
        """Change exactly one remaining visit, preserving gestures and the departure pose."""
        source, target = edit.source, edit.target
        visits = [i for i, step in enumerate(steps) if step.startswith("go_")]
        if not visits or (source == "current" and visits[0] != 0):
            return None
        matches = [i for i in visits if steps[i][3:] == source]
        if source == "current":
            matches = [0]
        if len(matches) != 1 or (target and target not in LABELS):
            return None
        i = matches[0]
        end = next((j for j in visits if j > i), len(steps) - int(steps[-1] == "return_origin"))
        if edit.placement in {"before", "after"}:
            at = i if edit.placement == "before" else end
            if (not target or len(visits) >= 4 or len(steps) - int(steps[-1] == "return_origin") >= 8
                    or "go_" + target in steps):
                return None
            # Don't change the antecedent of a pending "nearest to it".
            if any(index == at and ref.anchor == "focus" for index, ref in self.references):
                return None
            refs = tuple((index + int(index >= at), ref) for index, ref in self.references)
            # An explicit relative order supersedes permission to optimise freely.
            return steps[:at] + ("go_" + target,) + steps[at:], replace(
                self, flexible=False, references=refs, alternatives=(), deferred=frozenset())
        group = ("go_" + target, *steps[i + 1:end]) if target else ()
        updated = steps[:i] + group + steps[end:]
        destinations = [s for s in updated if s.startswith("go_")]
        if target and any(j != i and steps[j] == "go_" + target for j in visits):
            return None
        refs = []
        for index, ref in self.references:
            if index == i:
                continue
            # Removing the antecedent must not silently retarget "nearest to it".
            if not target and index == end and ref.anchor == "focus":
                return None
            refs.append((index if index < i else index + len(group) - (end - i), ref))
        return updated, replace(self, flexible=self.flexible and len(destinations) > 1,
                                references=tuple(refs), alternatives=(), deferred=frozenset())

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


EDIT_VERB = re.compile(r"\b(?:replace|swap|change|switch|skip|remove|drop|add|insert|include)\b")


def tour_edit(phrase):
    """Only an explicit, standalone edit may reuse part of an existing itinerary."""
    body = REQUEST.sub("", CHANGE.sub("", phrase)).removesuffix(" please")
    if NEGATIVE.search(body) or re.search(r"\b(?:and|then|or|unless)\b", body):
        return None
    placement = "replace"
    if match := re.fullmatch(r"(?:add|insert|include) (?:(?:a )?stop at )?(.+?) (before|after) (.+)", body):
        new, placement, source = match.groups()
        target = destination(new) or "unknown"
    elif re.search(r"\b(?:before|after)\b", body):
        return None
    elif match := re.fullmatch(r"(?:replace|swap|change|switch) (.+?) (?:with|for|to) (.+)", body):
        source, new = match.groups()
        target = destination(new)
        if target not in LABELS:
            target = "unknown"  # Never turn an unrecognised replacement into a removal.
    elif match := re.fullmatch(r"(?:skip|remove|drop) (.+?)(?: from (?:the|my) (?:tour|route|trip))?", body):
        source, target = match[1], None
    else:
        return None
    key = "current" if source in {"this stop", "the current stop"} else destination(source)
    if key == "current" or key in LABELS:
        return VisitEdit(key, target, placement)
    if placement != "replace":
        return VisitEdit("unknown", target, placement)
    return None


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
    if RELATION.search(text.lower()):
        temporal = temporal_steps(text, BACK, LABELS)
        if temporal:
            return temporal, Tour(False)
        # Preserve lesson and inspection planning. An unresolved dependency
        # between travel clauses must never degrade to an unordered visit.
        phrase = clean(text)
        if len(TRAVEL.findall(phrase)) > 1 and not re.search(
                r"\b(?:read|inspect|describe|explain|lecture|slide|check|observe)\b", phrase):
            return ()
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
            if not ref or ref.verb != "go" or ref.tail or (stops and ref.anchor == "route"):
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
    # Between visits there may still be gestures due at the current location.
    first = next((i for i, step in enumerate(steps) if step.startswith("go_")), None)
    if first is None:
        return "Should I " + describe_steps(steps) + "?"
    groups = stop_groups(steps[first:])
    gestures = [group[1:] for group in groups]
    common = tour.flexible and all(actions == gestures[0] for actions in gestures)
    visits = []
    for group in groups:
        location = "the " + spatial_label(group[0][3:])
        if not common and group[1:]:
            location += " and " + describe_steps(group[1:]) + " there"
        visits.append(location)
    prompt = "Should I "
    if first:
        prompt += describe_steps(steps[:first]) + " here, then "
    if tour.flexible:
        prompt += "visit " + ", ".join(visits[:-1]) + " and " + visits[-1] + " in any order"
    else:
        prompt += "visit " + ", then ".join(visits)
    if tour.alternatives:
        blocked = " and the ".join(spatial_label(key) for key in tour.alternatives)
        prompt = "I can't reach the " + blocked + ". As an alternative, " + prompt[0].lower() + prompt[1:]
    if common and gestures[0]:
        prompt += ", " + describe_steps(gestures[0]) + " at each stop"
    if steps[-1] == "return_origin":
        prompt += " and return to where I started" if tour.origin else " and come back here"
    return prompt + "?"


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
