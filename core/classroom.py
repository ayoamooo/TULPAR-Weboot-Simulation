"""Interactive, interruptible classroom tasks. Webots calls stay on its own thread."""

from dataclasses import dataclass
from base64 import b64encode
import os
from pathlib import Path
import subprocess
from queue import Full
import re
import struct
import zlib

from core.classroom_drive import ClassroomDrive
from core.classroom_map import LABELS, relative_positions
from core.classroom_plan import (
    FACE,
    NEGATIVE,
    REQUEST,
    TRAVEL,
    Plan,
    clarification,
    clean,
    describe_steps,
    destination,
    direct_plan,
    infer_plan,
    student_desk,
)
from core.dialogue import DialogueError, generate_local_vision_summary


def encode_camera(width, height, bgra):
    """Webots supplies BGRA. Encode an RGB PNG entirely in memory."""
    if not bgra or len(bgra) != width * height * 4:
        raise DialogueError("No valid camera frame")

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rgb = bytearray(width * height * 3)
    for channel in range(3):
        rgb[channel::3] = bgra[2 - channel :: 4]
    lines = b"".join(b"\0" + rgb[p : p + width * 3] for p in range(0, len(rgb), width * 3))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(lines, 2))
        + chunk(b"IEND", b"")
    )


def read_heading(png):
    """Prefer the largest legible English line. Never execute recognised text."""
    if os.name != "nt":
        return None
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(Path(__file__).with_name("read_slide.ps1")),
            ],
            input=b64encode(png),
            capture_output=True,
            timeout=6,
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return heading_from_lines(result.stdout.decode("utf-8", errors="replace"))


def heading_from_lines(lines):
    candidates = []
    for line in lines.splitlines():
        height, _, words = line.partition(" ")
        if (
            height.isdecimal()
            and int(height) >= 9
            and 3 <= len(words) <= 100
            and re.search(r"[a-zA-Z]{3}", words)
            and not re.search(r"(.)\1{4,}", words)
        ):
            candidates.append((int(height), words))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    return None


@dataclass(frozen=True)
class Request:
    epoch: int
    text: str
    history: tuple
    state: str
    frame: tuple | None = None

    def run(self):
        if self.frame is None:
            return infer_plan(self.text, self.history, self.state)
        png = encode_camera(*self.frame)
        if re.search(r"\b(read|text|written|title|says?|what(?:'s| is) on)\b", clean(self.text)):
            heading = read_heading(png)
            if heading:
                return Plan(response="I can read the words: " + heading)
        summary = generate_local_vision_summary(png, self.text)
        return Plan(response=summary, emotion="neutral")


class Classroom:
    def __init__(self, c):
        self.c = c
        self.drive = ClassroomDrive(c.robot)
        self.last_place = None
        self.saved = None
        self.reset()

    def reset(self):
        self.drive.cancel()
        self.queue = []
        self.current = None
        self.wait_until = 0.0
        self.question = ""
        self.proposed = ()
        self.clarify = ""
        self.mentioned = None
        self.expires = 0.0
        self.waiting_image = False

    def cancel(self, *, remember=False):
        c = self.c
        if remember and (self.current or self.queue):
            steps = (self.current, *self.queue) if self.current else tuple(self.queue)
            self.saved = (Plan(steps), self.question)
        elif not remember:
            self.saved = None
        self.reset()
        c.tracks(0, 0)
        c.action = c.target = c.active_target_id = None
        c.approach_motion_started = False
        c.cancel_pending_dialogue()

    def positions(self):
        c = self.c
        if not self.drive.key:
            self.drive.refresh()
        return relative_positions(
            self.drive.places, c.gps.getValues()[:2], c.imu.getRollPitchYaw()[2]
        )

    def location_question(self, phrase):
        query = re.fullmatch(
            r"(?:where (?:is|are)|where's|how far (?:is|are)(?: you from)?|"
            r"how far away (?:is|are)) (.+?)(?: from (?:you|here))?",
            phrase,
        )
        if not query:
            return False
        key = destination(query[1], self.drive.key or self.last_place)
        if not key:
            return False
        positions = self.positions()
        if key not in positions:
            self.c.say("I can't get my position right now.")
            return True
        distance, direction = positions[key]
        verb = "are" if key == "windows" else "is"
        self.c.say(f"The {LABELS[key]} {verb} {direction}, about {distance:.1f} metres away.")
        self.mentioned = key
        return True

    def request(self, text, frame=None):
        c = self.c
        c.cancel_pending_dialogue()
        state = c.describe_scene("status") + " " + c.describe_scene("visible_objects")
        if self.last_place:
            state += " Last destination: " + LABELS[self.last_place] + "."
        if frame is None:
            state += (
                " Map relative to me, straight-line metres (not camera observations): "
                + ", ".join(
                    f"{key} {d:.1f} {direction}" for key, (d, direction) in self.positions().items()
                )
            )
        job = Request(c.dialogue_epoch, text, tuple(c.dialogue_history), state, frame)
        try:
            c.dialogue_requests.put_nowait(job)
        except Full:
            self.fail("busy")
            return
        self.waiting_image = frame is not None
        c.dialogue_pending_epoch = c.dialogue_epoch
        c.set_emotion("thinking")
        c.log("classroom_model", "requested", image=self.waiting_image)

    def receive(self, job, plan):
        c = self.c
        if c.emergency_stop or job.epoch != c.dialogue_epoch:
            return
        if job.frame is not None:
            self.waiting_image = False
            if not plan:
                self.fail("vision")
                return
            self.current = None
            self.wait_until = c.robot.getTime() + 1.0
        if not plan:
            c.set_emotion("neutral")
            c.say("I couldn't interpret that locally. Try naming the place or gesture.")
            return
        if plan.steps:
            self.accept(plan, job.text)
            return
        c.dialogue_history.extend((("user", job.text), ("assistant", plan.response)))
        c.dialogue_history = c.dialogue_history[-8:]
        c.set_emotion(plan.emotion)
        c.say(plan.response)
        c.log("classroom_model", "answered", image=job.frame is not None)

    def accept(self, plan, text):
        c = self.c
        if c.emergency_stop:
            return
        if any(s.startswith(("go_", "face_")) for s in plan.steps) and c.mode != "floor":
            c.say("My tracks are locked on the desk. Please select floor mode first.")
            return
        if plan.confirm:
            if self.current:
                self.cancel(remember=True)
            self.proposed = plan.steps
            self.expires = c.robot.getTime() + 20.0
            self.question = text
            c.set_emotion("thinking")
            c.say("Should I " + describe_steps(plan.steps) + "?")
            c.log("classroom_plan", "confirmation_requested", count=len(plan.steps))
            return
        self.cancel(remember=True)
        self.question = text
        self.queue = list(plan.steps)
        c.log("classroom_plan", "accepted", steps=self.queue.copy())
        self.advance()

    def handle(self, text):
        c = self.c
        phrase, now = clean(text), c.robot.getTime()
        if not phrase:
            c.say("Yes?")
            return
        if not self.proposed and phrase in (
            "yes",
            "yes please",
            "confirm",
            "do it",
            "go ahead",
            "no",
        ):
            c.say("There is no pending request.")
            return
        if self.proposed and now > self.expires:
            self.proposed = ()
            if phrase in ("yes", "yes please", "do it", "confirm", "go ahead"):
                c.say("That request has expired. Please tell me the destination again.")
                return
        if self.proposed:
            if phrase in (
                "yes",
                "yes please",
                "correct",
                "sure",
                "do it",
                "go ahead",
                "that's right",
                "confirm",
            ):
                self.accept(Plan(self.proposed), self.question)
                return
            if phrase in ("no", "no thanks", "never mind", "no thank you"):
                self.proposed = ()
                c.say("Okay, cancelled.")
                return
        self.proposed = ()
        if self.clarify and now <= self.expires and not NEGATIVE.search(phrase):
            combined = self.clarify + " " + phrase
            key = destination(phrase) or student_desk(combined)
            if key in ("desk",) or (key and key[0].isdigit()):
                self.accept(Plan(("go_" + key,)), text)
                return
            if re.fullmatch(
                r"(?:the )?(?:first|second|third|fourth|last|window|door)(?: one| side| row)?",
                phrase,
            ):
                self.clarify = combined
                c.say(
                    "Which row, counting from the front?"
                    if "window" in combined or "door" in combined
                    else "On the window side or the door side?"
                )
                return
        self.clarify = ""
        if re.search(r"\b(?:and|then) (?:not|don't|do not)$", phrase):
            self.cancel(remember=True)
            c.say("I heard an unfinished instruction. Can you repeat the whole request?")
            return
        if phrase in (
            "pause",
            "hold on",
            "wait",
            "pause the task",
            "pause for a moment",
            "wait a second",
        ):
            self.cancel(remember=True)
            c.say("Paused.", utterance_type="safety")
            return
        if phrase in (
            "resume",
            "continue",
            "continue the previous task",
            "continue what you were doing before",
            "finish the previous task",
            "resume the previous task",
            "carry on",
        ):
            if self.saved:
                plan, original = self.saved
                self.saved = None
                self.accept(plan, original)
            else:
                c.say("I don't have a suspended task.")
            return
        if phrase in ("where were you", "where did you go", "where did you go last"):
            c.say(
                "My last destination was the " + LABELS[self.last_place] + "."
                if self.last_place
                else "I haven't reached a destination yet."
            )
            return
        if phrase in ("what can you do", "where can you go"):
            c.say(
                "I can find the screen, board, desks, windows, door and bookshelf. I can also look around, read the camera view and wave."
            )
            return
        if self.location_question(phrase):
            return
        if phrase in ("never mind", "forget it", "cancel that", "no thanks"):
            self.cancel()
            c.say("Cancelled.", utterance_type="safety")
            return
        if not NEGATIVE.search(phrase) and re.match(r"^(?:actually |no |i meant |i mean )", phrase):
            obj = re.sub(r"^(?:actually |no |i meant |i mean )", "", phrase)
            if key := destination(obj, self.drive.key or self.last_place):
                self.accept(Plan(("go_" + key,)), text)
                return
        plan = direct_plan(text, self.mentioned or self.drive.key or self.last_place)
        self.mentioned = None
        if plan:
            self.accept(plan, text)
            return
        if question := clarification(text):
            self.cancel(remember=True)
            self.clarify = re.sub(
                r"^(?:over |up )?(?:to |towards |near )?",
                "",
                TRAVEL.sub("", REQUEST.sub("", phrase), count=1).strip(),
            )
            self.expires = now + 20.0
            c.say(question.response)
            return
        body = REQUEST.sub("", phrase)
        if (
            TRAVEL.match(body)
            or FACE.match(body)
            or self.waiting_image
            or phrase.startswith("actually ")
        ):
            self.cancel(remember=True)
        self.request(text)

    def fail(self, reason):
        c = self.c
        c.stop("classroom_" + reason, announce=False)
        c.say(
            {
                "blocked": "I can't find a clear path. I'll stay here.",
                "sensor_fault": "I lost a sensor reading. I've stopped.",
                "timeout": "I stopped because I couldn't make progress.",
                "vision": "I couldn't analyse the camera image locally.",
            }.get(reason, "I stopped the task."),
            utterance_type="safety",
        )

    def advance(self):
        c = self.c
        if c.emergency_stop or not self.queue:
            return
        step = self.current = self.queue.pop(0)
        now = c.robot.getTime()
        c.log("classroom_step", "started", skill=step)
        if step.startswith(("go_", "face_")):
            kind, key = step.split("_", 1)
            if c.mode != "floor" or not self.drive.start(c, key, face_only=kind == "face"):
                self.fail("blocked")
                return
            c.active_target_id = "scene-" + key
            c.action = "approach"
            c.target = self.drive.places[key].face
            if c.camera_view == "side":
                c.set_camera_view("robot")
            c.set_emotion("thinking")
            c.say(
                ("I'll turn towards the " if kind == "face" else "Heading to the ")
                + LABELS[key]
                + "."
            )
        elif step.startswith("wave"):
            c.command("greet" if step == "wave" else step)
        elif step == "inspect":
            c.head_motion.aim = ((0.0, -0.18), now + 5.0)
            c.head_motion.gesture = None
            self.wait_until = now + 0.85
        elif step.startswith("look_"):
            c.head_motion.look(step[5:], now)
            self.wait_until = now + 1.3
        elif step.startswith("show_"):
            c.set_emotion(step[5:])
            self.wait_until = now + 1.65
        elif step in ("nod", "shake"):
            c.head_motion.signal(step, now)
            self.wait_until = now + 1.7

    def update(self):
        c = self.c
        now = c.robot.getTime()
        if now > self.expires:
            self.clarify = ""
            self.proposed = ()
        if c.emergency_stop or self.waiting_image:
            return
        if self.drive.key:
            result = self.drive.step(c)
            if result == "running":
                return
            if result != "arrived":
                self.fail(result)
                return
            self.last_place = self.drive.key
            label = LABELS[self.last_place]
            c.tracks(0, 0)
            c.action = c.target = c.active_target_id = None
            c.approach_motion_started = False
            c.set_emotion("happy")
            if not self.queue or self.queue[0] in {"nod", "shake"}:
                c.say(
                    ("I'm facing the " if self.drive.face_only else "I've reached the ")
                    + label
                    + "."
                )
            c.log(
                "classroom_route", "arrived", target_id=self.last_place, replans=self.drive.replans
            )
            self.drive.cancel()
            self.current = None
            self.wait_until = now + 0.32
        if c.action or now < self.wait_until:
            return
        if self.current == "inspect":
            image = c.camera.getImage()
            if not image:
                self.fail("vision")
                return
            self.request(self.question, (c.camera.getWidth(), c.camera.getHeight(), bytes(image)))
            return
        self.current = None
        if self.queue:
            self.advance()
