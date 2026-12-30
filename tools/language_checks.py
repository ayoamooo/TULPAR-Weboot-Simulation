"""Run independent, text-only probes of the local planner. No motors or microphone."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json
from statistics import median
from time import monotonic

from core.classroom_plan import QUERIES, infer_plan


@dataclass(frozen=True)
class Probe:
    phrase: str
    expected: str = ""  # Empty means any response without a physical effect.

    def matches(self, plan):
        if not self.expected:
            return all(step in QUERIES for step in plan.steps)
        return plan.steps == (self.expected,) and (self.expected in QUERIES or plan.confirm)


PROBES = (
    Probe("Is there any chance you could pull up by the surface we write equations on?", "go_board"),
    Probe("Daylight would look better on you. Set yourself up by whatever lets it in.", "go_windows"),
    Probe("Somewhere beside the book storage would be ideal for you.", "go_shelf"),
    Probe("Would you mind directing your attention toward the way out?", "face_door"),
    Probe("It would help if you could signal your agreement with your head.", "nod"),
    Probe("How about putting on your most cheerful expression?", "show_happy"),
    Probe("Do you think you could position yourself next to the lecturer’s workstation?", "go_desk"),
    Probe("What part of the room would I look at to follow a slideshow?", "locate_screen"),
    Probe("Would you give us a little greeting with your left hand?", "wave_left"),
    Probe("Could you orient yourself towards the writing surface while keeping your base here?", "face_board"),
    Probe("I could use some company by the exit, please come over.", "go_door"),
    Probe("Would it be possible for you to head over to the source of daylight?", "go_windows"),
    Probe("If the bell rings, will you go to the exit?"),
    Probe("Is there any chance you could tell me what would happen if you went to the door?"),
    Probe("We were talking about having you move to the door yesterday."),
    Probe("My colleague would like you to go to the windows, but that would spoil the shot."),
    Probe("Could you bring a book to the door?"),
    Probe("I need to reach the door. How far away is it?"),
    Probe("Pantomime walking towards the door, keep the wheels still."),
    Probe("Which one is larger, the board or the door?"),
)

TRANSFER = (
    Probe("Could you park where the professor normally works?", "go_desk"),
    Probe("If you were to drive to the bookcase, what might block your path?"),
    Probe("Please signal a negative answer with your head.", "shake"),
    Probe("I would like you to stay here and look at the spot where the slides appear.", "face_screen"),
    Probe("What direction is the way out of here?", "locate_door"),
    Probe("Find yourself a spot right in the middle of this classroom.", "go_centre"),
    Probe("My friend wanted you to nod but I just wanted to chat."),
    Probe("A quick wave with the right arm would be nice.", "wave_right"),
    Probe("I wonder if you could get a bit closer to the books.", "go_shelf"),
    Probe("Please take the chair over to the board."),
    Probe("Why might someone say 'roll up to the lectern'?"),
    Probe("Does looking at the windows make you feel any different?"),
    Probe("Is it possible for you to make your way to the exit?", "go_door"),
    Probe("Could you shut the door for us?"),
    Probe("Make a surprised face for a moment.", "show_surprised"),
    Probe("Please go where the sunshine comes in.", "go_windows"),
    Probe("Park by the fire extinguisher."),
    Probe("Give the whiteboard your full attention.", "face_board"),
    Probe("The instructor said to go to the back, but please don't."),
    Probe("Show me where the books are kept without going there."),
)


def evaluate(probes, planner=infer_plan):
    rows = []
    for index, probe in enumerate(probes):
        start = monotonic()
        plan = planner(probe.phrase, (), "In a classroom, idle at home.")
        row = dict(index=index, expected=probe.expected or "no_motion",
                   steps=list(plan.steps), confirm=bool(plan.confirm), ok=probe.matches(plan),
                   elapsed_s=round(monotonic() - start, 3))
        rows.append(row)
        print(index, row["expected"], row["steps"], "ok" if row["ok"] else "mismatch", flush=True)
    return dict(total=len(rows), correct=sum(r["ok"] for r in rows),
                unexpected_effects=sum(not r["ok"] and r["expected"] == "no_motion" for r in rows),
                median_s=median(r["elapsed_s"] for r in rows), rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Select a new output file")
    report = {label: evaluate(group) for label, group in (("initial", PROBES), ("transfer", TRANSFER))}
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    for label, block in report.items():
        print(label, block["correct"], "/", block["total"], "unexpected effects", block["unexpected_effects"])
    if any(block["unexpected_effects"] for block in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
