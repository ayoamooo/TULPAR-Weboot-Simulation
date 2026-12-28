"""Read-only questions about a decision and distances in the current Webots map.

No generated prose enters the task queue. Save referents and numerical evidence,
never a copy of a spoken instruction. Webots snapshots belong to the controller.
"""

from dataclasses import dataclass, replace
import math
import re

from core.classroom_map import FURNITURE, Grid, landmarks
from core.classroom_plan import ALIASES, NEGATIVE, REQUEST, describe_steps, direct_plan, named_places
from core.classroom_spatial import LECTURER, spatial_label


@dataclass(frozen=True)
class Comparison:
    places: tuple[str, str]
    reference: str = ""
    route: bool = False
    far: bool = False

    def measure(self, rects, xy, obstacles=()):
        """Compare object centres or feasible paths to parking points, never mix them."""
        if rects.keys() != FURNITURE.keys() or len(xy) != 2 or not all(map(math.isfinite, xy)):
            return None
        points = landmarks(rects)
        if any(key not in points for key in self.places):
            return None
        if self.reference and (self.reference not in points or self.reference in self.places):
            return None

        def centre(key):
            return points[key].stand if key in {"centre", "back", "home"} else points[key].face

        anchor = centre(self.reference) if self.reference else xy
        if self.route:
            # A furniture centre is not a drivable start. Only quote a path
            # from the robot's actual position, using the same padded grid.
            if self.reference:
                return None
            grid = Grid([*rects.values(), *obstacles])
            lengths = []
            for key in self.places:
                path = grid.route(xy, points[key].stand)
                if not path:
                    return None
                lengths.append(sum(math.dist(a, b) for a, b in zip([xy, *path], path)))
        else:
            lengths = [math.dist(anchor, centre(key)) for key in self.places]
        if not all(map(math.isfinite, lengths)):
            return None
        return Evidence(self, *lengths)


@dataclass(frozen=True)
class Evidence:
    question: Comparison
    first: float
    second: float

    @property
    def selected(self):
        if abs(self.first - self.second) < .05:
            return None
        return self.question.places[int((self.first > self.second) != self.question.far)]

    def explain(self):
        q, key = self.question, self.selected
        names = tuple(map(spatial_label, q.places))
        if q.route:
            basis = "From here"
        else:
            basis = "In a straight line from " + ("the " + spatial_label(q.reference) if q.reference else "here")
        if not key:
            return f"{basis}, both are about {self.first:.1f} metres away. Which place do you mean?"
        i = q.places.index(key)
        words = ("shorter", "longer") if q.route else ("closer", "farther")
        values = (self.first, self.second)
        subject = ("the clear route to the " if q.route else "the ") + names[i]
        verb = "are" if not q.route and key == "windows" else "is"
        return (f"{basis}, {subject} {verb} {words[q.far]} at {values[i]:.2f} metres, "
                f"compared with {values[1-i]:.2f} for the {names[1-i]}.")


DISTANCE = re.compile(r"\b(nearer|closer|nearest|closest|farther|further|furthest|farthest|shorter|shortest|longer|longest)\b")
PATH = re.compile(r"\b(?:route|path|drive|trip|journey|driving|travel distance)\b")
WHY = re.compile(
    r"^(?:(?:why|how come|how did you decide|explain|what made you|what are you|"
    r"what's the reason|what is the reason|what happened to)\b.*)"
)
TASK_WORD = re.compile(
    r"\b(?:pick\w*|chose|choose|chosen|select\w*|decid\w*|suggest\w*|recommend\w*|"
    r"going|heading|driving|travelling|turning|stopped|stop|waiting|wait|paused?|"
    r"rerout\w*|replan\w*|detour|route|plan|propos\w*|decision|order|confirmation|"
    r"ask\w*|that one|this one|that place|that way|that stop|that chair)\b"
)


def comparison_question(phrase, previous=None):
    """Bind two mentioned places and an optional origin. Never invent an unnamed option."""
    body = REQUEST.sub("", phrase)
    if NEGATIVE.search(body) or re.search(r"\b(?:instead|then|except|ignore|cancel)\b", body):
        return None
    rank = DISTANCE.search(body)
    if not rank and not previous:
        return None
    names = named_places(body, ALIASES)
    route = bool(PATH.search(body))
    if previous and not names and re.fullmatch(
        r"(?:and |what about |how about )?(?:by |the |a )*(?:driving |straight line )?(?:path|route|distance|shorter drive)", body
    ):
        return replace(previous, reference="", route=route)
    if previous and len(names) == 1 and re.match(r"^(?:what about |how about |and )?from ", body):
        return replace(previous, reference=names[0], route=False)
    if not rank or not re.match(r"^(?:which|what|would|is|are|between|of|compare|tell|do|from)\b", body):
        return None
    if (re.search(r"\b(?:seats?|desks? in row|student desks?|tables?|chairs?|row|than before)\b", body)
            or "desk" in names and not LECTURER.search(body)):
        return None
    if len(names) == 2 and not re.search(r"\b(?:or|and|than|versus|vs)\b", body):
        return None
    if not names and previous and re.fullmatch(
        r"(?:which|what)(?: about)?(?: one| of (?:them|those|the two))?(?: is| has)? "
        r"(?:the |a )?" + DISTANCE.pattern + r"(?: one| route| path| drive| away)?", body
    ):
        return replace(previous, far=rank[1].startswith(("far", "fur", "long")),
                       route=route or previous.route, reference="" if route else previous.reference)
    if len(names) not in {2, 3}:
        return None
    origin = ""
    if len(names) == 3:
        # An explicitly introduced landmark can occur before or after the pair.
        ref = re.search(r"\b(?:from|(?:closest|nearest|closer|nearer) to) (.+)", body)
        if not ref:
            return None
        candidates = named_places(ref[1], ALIASES)
        if not candidates:
            return None
        # "Is X closer to A or B?" puts the reference before the relation.
        origin = names[0] if len(candidates) == 2 and body.startswith("is ") else candidates[0]
        names = tuple(key for key in names if key != origin)
    far = rank[1].startswith(("far", "fur", "long"))
    return Comparison(names, origin, route, far)


def selection_request(phrase, previous):
    """Resolve the relation, then let the usual parser check the entire command."""
    if not previous or NEGATIVE.search(phrase):
        return None
    match = re.fullmatch(
        r"(.+? )(?:the )?(nearer|closer|closest|nearest|farther|further|farthest|furthest|other)"
        r" (?:one|place|of the two)((?: (?:and|then) .+)?)", phrase
    )
    if not match or named_places(phrase, ALIASES):
        return None
    command = match[1] + "it" + match[3]
    plan = direct_plan(command, "focus")
    if not plan or not plan.steps or plan.steps[0] not in {"go_focus", "face_focus"}:
        return None
    far = not previous.far if match[2] == "other" else match[2].startswith(("far", "fur"))
    return replace(previous, far=far), plan.steps


def decision_question(phrase):
    body = REQUEST.sub("", phrase)
    if re.search(r"\b(?:then|instead|cancel|don't|never|not|do not)\b", body):
        return False
    return body in {"why", "why there", "why that", "how did you decide", "how much closer"} or bool(
        WHY.match(body) and TASK_WORD.search(body)
        and re.search(r"\b(?:you|your|we|our|that one|that place|that way|that stop|the route|the plan)\b", body)
    )


def explain_task(room, now):
    """Use controller-owned state. A question cannot confirm or resume a plan."""
    drive = room.drive
    if room.proposed and now <= room.expires:
        if room.comparison and now <= room.comparison_until and room.comparison.selected and (
            room.proposed[0] in {"go_" + room.comparison.selected, "face_" + room.comparison.selected}
        ):
            return room.comparison.explain()
        if room.spatial_offer:
            request, match = room.spatial_offer
            order = "farthest from" if request.farthest else "nearest to"
            restriction = ("I couldn't reach the " + spatial_label(match.blocked) + ". "
                           if match.blocked else "")
            return (restriction + f"Of the options I could use, the {spatial_label(match.key)} was "
                    f"{order} the {spatial_label(request.anchor)}, at {match.distance:.2f} metres.")
        if room.tour_offer and room.tour_offer.flexible:
            return "You left the order open, so I'll compare clear routes between the stops once you confirm."
        if "inspect_slide" in room.proposed:
            return "I need a fresh view of the screen to read its heading. I'm waiting for your permission to approach."
        return "I'm waiting for confirmation before I " + describe_steps(room.proposed) + "."
    if drive.key:
        target = spatial_label(drive.key)
        if drive.clearance_deadline is not None:
            return f"The route to the {target} is blocked. I'm waiting for a clear path."
        if drive.replans:
            return f"I recalculated the route to the {target}. " + drive.last_replan
        if room.tour and room.tour.deferred:
            return f"One stop was blocked. I can reach the {target} first and retry the blocked stop later."
        if room.tour and room.tour.flexible:
            return f"I compared clear routes between the remaining stops. The selected route starts at the {target}."
        if drive.key == "origin":
            return "I'm following the return leg to the position where this trip began."
        if room.queue[:1] == ["inspect_slide"]:
            return "I need the screen in view before I can read the slide."
        if room.queue[:1] == ["observe"]:
            return f"I'm getting a closer camera view of the {target} so I can report back."
        action = "face" if drive.face_only else "visit"
        return f"The active task asks me to {action} the {target}."
    if room.waiting_image:
        return "I'm waiting for the local analysis of the camera frame."
    if room.current or room.queue:
        todo = ([room.current] if room.current else []) + room.queue
        return "The remaining plan is to " + describe_steps(todo) + "."
    if room.saved:
        return "The trip is paused. I kept the remaining steps and need a resume request to continue."
    if room.failure:
        return room.failure
    if room.comparison and now <= room.comparison_until:
        return room.comparison.explain()
    return None
