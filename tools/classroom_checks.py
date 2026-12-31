"""Isolated Aktobe checks. Never imported by a normal Webots launch.

Run from the repository root with Python on Windows. Every launch receives an
isolated copy of the scene and a fresh controller. The standard suites never
open the microphone. Only tools.acoustic_check can opt in to the local device.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import json
import hashlib
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

SUITES = (
    "latency", "relative", "tour", "spatial", "conversation", "trip_voice",
    "trip", "trip_reverse", "lesson", "lesson_reverse", "free", "panel",
    "seat", "slide", "alternate", "roundtrip", "memory", "board", "desk",
)

PHRASES = (
    "wave", "did anybody rearrange the furniture", "go to the chair that just moved and wave",
    "pause", "resume", "go to the nearest empty seat", "stop",
    "could you find out what today's session is about", "yes",
    "go to the bookshelf and look at it then come back and tell me what you saw",
    "what did you see there",
    "go to the screen and look at it then come back and tell me what you saw",
    "what did you see at the bookshelf",
    "what did you see at the screen",
    "go to the board and look at it then come back and tell me what you saw",
    "go to the teacher's desk and look at it then come back and tell me what you saw",
)
CONDITIONS = (False, True, True, False, False, True)


def fixture_phrases(suite):
    """Synthesise only inputs the suite will send through say(index).

    The free-form and latency cases build their own continuous recogniser.
    An unexpected say(index) still fails because its decoded list is empty.
    """
    selections = {
        "latency": (), "conversation": (), "trip": (), "trip_reverse": (),
        "lesson": (), "lesson_reverse": (), "free": (8,), "tour": (8,),
        "trip_voice": (8,), "spatial": (8,), "relative": (8,), "panel": (0,),
        "seat": (1, 2, 3, 4, 5, 6), "slide": (7, 8), "alternate": (7, 8),
        "roundtrip": (8, 9, 10), "memory": (8, 9, 11, 12, 13),
        "board": (8, 10, 14), "desk": (8, 10, 15),
    }
    return tuple(PHRASES[i] for i in selections[suite])


def execution_mode(suite):
    return "realtime" if suite in {"latency", "panel", "slide", "alternate", "acoustic", "soak", "active"} else "fast"


def return_error(c, origin, visit, *, limit=.06, heading=None):
    """Measure against this trip's departure, including after a change of plan."""
    error = math.dist(origin, c.gps.getValues()[:2])
    row = dict(visit=visit, error_m=error, limit_m=limit)
    if heading is not None:
        angle = abs(math.remainder(c.imu.getRollPitchYaw()[2] - heading, math.tau))
        row.update(error_rad=angle, limit_rad=.1)
    c.qa_returns.append(row)
    return error


def tick(c, step):
    # Keep the Webots clock close to wall time during inference. Otherwise a
    # cold vision request can consume the entire simulated return journey.
    paced = {"memory", "lesson", "lesson_reverse", "roundtrip", "board", "desk", "trip", "trip_reverse", "trip_voice", "conversation", "spatial", "relative"}
    if os.environ["QA_SUITE"] in (paced | {"active-smoke"}) and c.dialogue_pending_epoch is not None:
        time.sleep(step / 1000)
    if c.robot.step(step) == -1:
        raise RuntimeError("Webots stopped early")
    c.update_robot_follow_view()
    c.update_face_animation()
    c.refresh_recognition()
    c.update_stop_measurement()
    c.process_voice_io()
    c.room.update()
    report = c.interaction.tick(c.robot.getTime())
    if report:
        c.log("interaction", "completed", **report)
    if c.action == "wave":
        c.update_wave()
    c.update_body_motion()
    if c.instruments.server:
        c.instruments.update(c)


def paired(c, step, say, folder):
    client = build_opener(ProxyHandler({}))
    # Exercise the speech engine and let the first interaction finish before
    # timing, so a cold greeting cannot contaminate only the first condition.
    say(0)
    for _ in range(125):
        tick(c, step)
    trials = []
    for i, enabled in enumerate(CONDITIONS):
        if enabled:
            with patch("core.telemetry.webbrowser.open"):
                c.instruments.open(c)
        c.set_emotion("neutral")
        for _ in range(50):
            tick(c, step)
        c.finish_interaction("setup")
        start = time.perf_counter()
        cpu = time.process_time()
        sim = c.robot.getTime()
        say(0)
        peak = 0
        samples = []
        ticks = []
        for j in range(115):
            before = time.perf_counter()
            tick(c, step)
            ticks.append(1000 * (time.perf_counter() - before))
            peak = max(peak, abs(c.pose_sensors[3].getValue() - 0.54))
            if enabled and j % 4 == 0:
                with client.open(c.instruments.url + "state", timeout=2) as response:
                    state = json.load(response)
                assert len(state["joints"]) == 6 and state["image"]
                samples.append(state["time"])
        duration = time.perf_counter() - start
        cpu_ms = (time.process_time() - cpu) * 1000
        assert not c.action and peak > .7
        events = [e for e in c.interaction.recent if e["started_sim"] >= sim
                  and e["kind"] == "greeting"]
        assert len(events) == 1 and events[0]["reason"] == "completed", events
        trials.append(dict(pair=i // 2 + 1, panel=enabled, wall_s=round(duration, 4),
                           cpu_ms=round(cpu_ms, 2), tick_p50_ms=round(statistics.median(ticks), 3),
                           tick_p95_ms=round(sorted(ticks)[109], 3),
                           unique_samples=len(set(samples)), peak_arm_rad=round(peak, 3),
                           events=events))
        c.instruments.close()
        print("QA pair", i, enabled, duration, cpu_ms, len(events), flush=True)
    (folder / "panel.json").write_text(json.dumps(trials, indent=2), encoding="utf8")


def roundtrip(c, step, say, folder, suite):
    room = c.room
    # Start away from spawn, facing a different direction.
    room.handle("go to the centre and face the board")
    for _ in range(850):
        tick(c, step)
        if not room.current and not room.queue:
            break
    assert room.last_place == "board"
    if suite == "memory":
        first = inspect_trip(c, step, say, folder, "shelf", 9)
        second = inspect_trip(c, step, say, folder, "screen", 11)
        assert first.description != second.description
        for index, item in ((12, first), (13, second)):
            say(index)
            tick(c, step)
            print("QA recall", item.target, c.last_utterance, flush=True)
            assert item.description in c.last_utterance and "seconds ago" in c.last_utterance
            assert not c.dialogue_pending_epoch and not room.drive.key
        return
    key, index = {"board": ("board", 14), "desk": ("desk", 15)}.get(suite, ("shelf", 9))
    inspect_trip(c, step, say, folder, key, index)


def inspect_trip(c, step, say, folder, key, index):
    room = c.room
    origin = tuple(c.gps.getValues()[:2])
    yaw = c.imu.getRollPitchYaw()[2]
    assert abs(origin[0] + 1.2) < .15
    request = room.request
    camera_start = None

    def capture(text, frame=None, **kwargs):
        nonlocal camera_start
        if frame:
            camera_start = time.monotonic()
            print("QA view", c.latest_recognition, flush=True)
            if os.getenv("QA_CAMERA") == "1":
                from core.classroom import encode_camera
                (folder / f"synthetic-{key}.png").write_bytes(encode_camera(*frame))
        return request(text, frame, **kwargs)

    room.request = capture
    say(index)
    for _ in range(4000):
        tick(c, step)
        assert not room.drive.key
        if c.dialogue_pending_epoch is None:
            break
    print("QA proposed", room.proposed, c.last_utterance, flush=True)
    assert room.proposed == ("go_" + key, "observe", "return_origin", "report_observation")
    say(8)
    trace = []
    for _ in range(12500):
        tick(c, step)
        if camera_start is not None and not room.waiting_image:
            print("QA camera response (wall s)", round(time.monotonic() - camera_start, 3), flush=True)
            camera_start = None
        if room.current and (not trace or trace[-1] != room.current):
            trace.append(room.current)
            print("QA step", room.current, c.gps.getValues(), c.latest_recognition, flush=True)
        if not room.current and not room.queue:
            break
    print("QA report", c.last_utterance, flush=True)
    assert trace == ["go_" + key, "observe", "return_origin"]
    assert room.last_inspection and room.last_inspection.description in c.last_utterance
    error = return_error(c, origin, key, heading=yaw)
    angle = c.qa_returns[-1]["error_rad"]
    print("QA return error", error, "metres", math.degrees(angle), "degrees", flush=True)
    assert error < .06 and angle < .1
    room.request = request
    if os.environ["QA_SUITE"] == "memory":
        return room.last_inspection
    say(10)
    for _ in range(4):
        tick(c, step)
    print("QA recall", c.last_utterance, flush=True)
    assert "seconds ago" in c.last_utterance and room.last_inspection.description in c.last_utterance
    assert not room.drive.key and not c.dialogue_pending_epoch


@contextmanager
def synthetic_turns(path, model):
    """Keep one streaming recogniser alive across a conversation, without opening the mic."""
    from queue import Queue
    from core.classroom_plan import room_count_query
    from core.experiment import frames, synthesise
    from core.free_speech import SpeechTurn, UnclearSpeech
    from core.microphone import VoskMicrophone
    from core.speech_robustness import noisy
    from core.speech_timing import TimedTranscript

    output = Queue()
    listener = VoskMicrophone(path, output.put, print, stop_assist=True,
                              free_speech_root=Path(os.environ["QA_ROOT"]), time_responses=True,
                              read_only_query=room_count_query)

    def recognise(prompt, *, snr=None, seed=0, allow_clarification=False):
        assert output.empty(), "Previous turn delivered an extra transcript"
        _, clips = synthesise([prompt])
        for frame in frames(noisy(clips[prompt], snr, seed)):
            listener.feed_frame(frame)
        turn = output.get(timeout=30)
        if isinstance(turn, TimedTranscript):
            if allow_clarification and isinstance(turn.transcript, UnclearSpeech):
                assert output.empty()
                return turn
            turn = turn.transcript
        assert isinstance(turn, SpeechTurn) and output.empty(), type(turn).__name__
        print("QA synthetic input", turn.text, flush=True)
        return turn

    try:
        listener.prepare_decoder(model)
        assert listener.second_pass, "Install local Whisper Small first"
        listener.second_pass.start()
        deadline = time.monotonic() + 60
        while not listener.second_pass.ready:
            assert not listener.second_pass.closed and time.monotonic() < deadline
            time.sleep(.05)
        yield recognise
        assert output.empty(), "Unexpected transcript after the final input"
    finally:
        listener.stop()


def free_speech(c, step, recognise, say):
    prompt = "Can you park by the spot where they keep the books and give me a wave?"
    c.transcripts.put(recognise(prompt))
    r = c.room
    for _ in range(5000):
        tick(c, step)
        assert not r.drive.key and not r.current and not r.queue
        if c.dialogue_pending_epoch is None:
            break
    print("QA proposal", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_shelf", "wave")
    say(8)
    trace = []
    for _ in range(9000):
        tick(c, step)
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        if not r.current and not r.queue and not c.action:
            break
    print("QA executed", trace, r.last_place, flush=True)
    assert trace == ["go_shelf", "wave"] and r.last_place == "shelf"
    assert not (r.current or r.queue or c.action or r.drive.key)

    # Follow up through the same keyboard entry point as the classroom console.
    c.dispatch_spoken_text("Where is the screen?", keyboard=True)
    assert r.mentioned == "screen" and r.last_place == "shelf"
    c.dispatch_spoken_text("Would you mind turning to face it?", keyboard=True)
    for _ in range(5000):
        tick(c, step)
        assert not r.drive.key and not r.current
        if c.dialogue_pending_epoch is None:
            break
    print("QA follow-up", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("face_screen",)
    c.dispatch_spoken_text("No", keyboard=True)
    assert not (r.proposed or r.drive.key or r.queue or r.current)


def relative_trip(c, step, recognise, say):
    """Use actual scene centres as an independent check on a mixed spoken itinerary."""
    from core.speech_timing import TimedTranscript
    r = c.room
    def nearest(prefix, anchor):
        point = r.drive.nodes[anchor].getPosition()[:2]
        keys = [key for key in r.drive.nodes if prefix(key)]
        return min(keys, key=lambda key: math.dist(r.drive.nodes[key].getPosition()[:2], point))

    seat = nearest(lambda k: k.startswith("chair_"), "shelf")
    desk = nearest(lambda k: k[0].isdigit(), "board")
    prompt = ("Go to the chair closest to where the books are kept and wave, "
              "then the desk closest to the board and nod, then come back.")
    turn = recognise(prompt, allow_clarification=True)
    if isinstance(turn, TimedTranscript):
        assert turn.transcript.gesture_conflict
        c.transcripts.put(turn)
        tick(c, step)
        print("QA first pass unresolved", c.last_utterance, flush=True)
        assert "nod your head" in c.last_utterance
        assert not (r.drive.key or r.current or r.queue or r.proposed or r.saved)
        assert c.dialogue_pending_epoch is None
        for _ in range(600):
            tick(c, step)
            assert not (r.drive.key or r.current or r.queue or r.proposed or r.saved)
            assert c.dialogue_pending_epoch is None
            if c.robot.getTime() - c.last_robot_speech_time > c.robot_speech_suppression_duration_s + .12:
                break
        else:
            raise AssertionError("Clarification speech guard did not clear")
        turn = recognise(prompt.replace("and nod,", "and nod your head,"))
        print("QA clarified with a fresh full utterance", flush=True)
    else:
        print("QA understood on first pass", flush=True)
    c.transcripts.put(turn)
    for _ in range(3000):
        tick(c, step)
        assert not (r.drive.key or r.current or r.queue)
        if c.dialogue_pending_epoch is None:
            break
    expected = ("go_" + seat, "wave", "go_" + desk, "nod", "return_origin")
    print("QA relative proposal", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == expected
    say(8)
    origin = tuple(c.gps.getValues()[:2])
    trace = []
    for _ in range(12000):
        tick(c, step)
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        if not (r.current or r.queue or c.action):
            break
    error = return_error(c, origin, "relative")
    print("QA relative executed", trace, "return error", error, c.last_utterance, flush=True)
    assert tuple(trace) == expected and error < .06
    assert not (r.current or r.queue or r.drive.key or r.saved)

    # A question in flight must not overwrite a later confirmed itinerary.
    c.dispatch_spoken_text(prompt, keyboard=True)
    pending = c.dialogue_pending_epoch
    assert pending is not None
    c.dispatch_spoken_text("Actually, visit the seat nearest the bookshelf and the desk closest "
                           "to the board in any order and nod at each stop", keyboard=True)
    assert c.dialogue_epoch != pending and c.dialogue_pending_epoch is None
    assert r.proposed == ("go_" + seat, "nod", "go_" + desk, "nod")
    c.dispatch_spoken_text("yes", keyboard=True)
    trace = []
    for _ in range(9000):
        tick(c, step)
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        if not (r.current or r.queue or c.action):
            break
    print("QA revised relative order", trace, c.last_utterance, flush=True)
    assert trace == ["go_" + desk, "nod", "go_" + seat, "nod"]
    assert not (r.current or r.queue or r.drive.key or r.saved or r.proposed)


def tour_trip(c, step, recognise, say):
    """Synthetic change during an announcement, then optimise and return to the actual departure."""
    r = c.room
    change = recognise("Actually, go to the door and wave instead.")
    visit = recognise("Visit the board, the back of the room and the screen "
                      "in any order and come back.")
    c.dispatch_spoken_text("Go to the bookshelf, nod, then the board and come back", keyboard=True)
    assert r.proposed == ("go_shelf", "nod", "go_board", "return_origin")
    c.dispatch_spoken_text("Yes", keyboard=True)
    for _ in range(28):
        tick(c, step)
    assert r.drive.key == "shelf"
    assert c.robot.getTime() - c.last_robot_speech_time < c.robot_speech_suppression_duration_s
    c.transcripts.put(change)
    tick(c, step)
    print("QA interrupted", r.proposed, c.last_utterance, flush=True)
    assert not (r.drive.key or r.saved or r.queue or r.current)
    assert r.proposed == ("go_door", "wave")
    say(8)
    trace = []
    for _ in range(7000):
        tick(c, step)
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        if not (r.current or r.queue or c.action):
            break
    print("QA replacement", trace, r.last_place, flush=True)
    assert trace == ["go_door", "wave"] and r.last_place == "door" and not r.saved

    for _ in range(1000):
        if c.robot.getTime() - c.last_robot_speech_time > c.robot_speech_suppression_duration_s + .12:
            break
        tick(c, step)
    c.transcripts.put(visit)
    tick(c, step)
    print("QA spoken tour", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_board", "go_back", "go_screen", "return_origin")
    assert not r.drive.key
    start = tuple(c.gps.getValues()[:2])
    say(8)
    tick(c, step)
    trace = []
    for _ in range(12000):
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
            print("QA visit", r.current, "pending", r.queue, flush=True)
        tick(c, step)
        if not (r.current or r.queue or c.action):
            break
    error = return_error(c, start, "flexible")
    print("QA tour", trace, "return error", error, c.last_utterance, flush=True)
    assert sorted(trace[:-1]) == ["go_back", "go_board", "go_screen"]
    assert trace[:-1] != ["go_board", "go_back", "go_screen"]
    assert trace[-1] == "return_origin" and error < .06
    assert not (r.current or r.queue or r.drive.key or r.saved)

    # Only the map input in this isolated check changes. No world or node edits.
    from core.classroom_map import Rect, read_furniture
    c.dispatch_spoken_text("Visit the board and the screen in any order", keyboard=True)
    c.dispatch_spoken_text("yes", keyboard=True)
    first = r.drive.key
    assert first in {"board", "screen"}
    other = "board" if first == "screen" else "screen"
    point = r.drive.places[first].stand
    rects = read_furniture(r.drive.nodes)
    rects["chair_3L_1"] = Rect(*point, .25, .22)
    with patch("core.classroom_drive.read_furniture", return_value=rects):
        for _ in range(18):
            tick(c, step)
            if r.drive.key != first:
                break
        print("QA temporary blockage", first, r.drive.key, r.queue, flush=True)
        assert r.drive.key == other and r.queue == ["go_" + first]
    arrivals = []
    for _ in range(6000):
        before = r.drive.key
        tick(c, step)
        if before and not r.drive.key:
            arrivals.append(r.last_place)
        if not (r.current or r.queue or c.action):
            break
    print("QA after reopening", arrivals, flush=True)
    assert arrivals == [other, first]

    # Ground the noisy request against the live room, then interrupt its first leg.
    far = recognise("Visit the seat farthest from the board, then the bookshelf.",
                    snr=12, seed=8107)
    for _ in range(1000):
        if c.robot.getTime() - c.last_robot_speech_time > c.robot_speech_suppression_duration_s + .12:
            break
        tick(c, step)
    board = r.drive.nodes["board"].getPosition()[:2]
    seats = {k: v.getPosition()[:2] for k, v in r.drive.nodes.items() if k.startswith("chair_")}
    target = max(seats, key=lambda k: math.dist(seats[k], board))
    c.transcripts.put(far)
    tick(c, step)
    print("QA noisy tour", target, r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_" + target, "go_shelf") and not r.drive.key
    say(8)
    for _ in range(28):
        tick(c, step)
    assert r.drive.key == target
    c.transcripts.put(change)
    tick(c, step)
    assert r.proposed == ("go_door", "wave") and not (r.drive.key or r.queue or r.saved or r.tour)
    print("QA noisy tour replaced", r.proposed, flush=True)

    # Inject a failed, explicitly addressed decode at the controller boundary.
    # This tests state transitions independently of the synthetic audio above.
    from core.free_speech import UnclearSpeech
    from core.speech_timing import TimedTranscript

    def unclear():
        now = time.monotonic()
        c.transcripts.put(TimedTranscript(UnclearSpeech(addressed=True), now, now, now, "whisper"))
        tick(c, step)

    unclear()
    assert not (r.proposed or r.saved or r.drive.key or r.current)
    c.dispatch_spoken_text("yes", keyboard=True)
    assert not (r.queue or r.current or r.drive.key)
    c.dispatch_spoken_text("Visit the door, then the bookshelf and come back.", keyboard=True)
    c.dispatch_spoken_text("yes", keyboard=True)
    for _ in range(28):
        tick(c, step)
    assert r.drive.key == "door"
    start = r.tour.origin
    unclear()
    assert r.saved and not (r.queue or r.current or r.drive.key or r.proposed)
    for _ in range(45):
        tick(c, step)
        assert not r.drive.key
    c.dispatch_spoken_text("resume", keyboard=True)
    assert r.drive.key == "door" and r.queue == ["go_shelf", "return_origin"]
    assert r.tour.origin == start and not r.saved
    print("QA unclear interruption and explicit resume", r.drive.key, r.queue, flush=True)
    edit = recognise("Please replace the bookshelf with the board.")
    c.transcripts.put(edit)
    tick(c, step)
    print("QA mid-trip edit", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_door", "go_board", "return_origin")
    assert not (r.current or r.queue or r.drive.key or r.saved)
    say(8)
    trace = []
    for _ in range(11000):
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        tick(c, step)
        if not (r.current or r.queue or c.action):
            break
    error = return_error(c, start.stand, "amended")
    print("QA amended itinerary", trace, "departure error", error, flush=True)
    assert trace == ["go_door", "go_board", "return_origin"] and error < .06
    c.dispatch_spoken_text("stop", keyboard=True)
    assert not (r.current or r.queue or r.drive.key or r.saved)

    # Test a strict visit using a transient map input, without modifying the room.
    from core.telemetry import snapshot
    addition = recognise("Please add the door before the screen.")
    c.dispatch_spoken_text("Visit the board and nod then the screen and wave then come back", keyboard=True)
    c.dispatch_spoken_text("yes", keyboard=True)
    assert r.drive.key == "board"
    route = ["nod", "go_screen", "wave", "return_origin"]
    origin = r.tour.origin
    blocked = read_furniture(r.drive.nodes)
    blocked["chair_3L_1"] = Rect(*r.drive.places["board"].stand, .25, .22)
    for attempt in range(2):
        with patch("core.classroom_drive.read_furniture", return_value=blocked):
            for _ in range(24):
                tick(c, step)
                if r.drive.clearance_deadline is not None:
                    break
            assert snapshot(c)["state"] == "Waiting for clearance"
            assert r.drive.key == "board" and r.queue == route and not r.drive.route
            for _ in range(20):
                tick(c, step)
            stopped = tuple(c.gps.getValues()[:2])
            for _ in range(24):
                tick(c, step)
            assert math.dist(stopped, c.gps.getValues()[:2]) < .01
            if attempt:
                c.transcripts.put(addition)
                tick(c, step)
        for _ in range(32):
            tick(c, step)
        assert r.drive.clearance_deadline is None
        if not attempt:
            assert r.drive.key == "board" and r.drive.route and r.queue == route and r.tour.origin == origin
            print("QA resumed fixed order after clearance", r.drive.key, r.queue, flush=True)
        else:
            assert not (r.drive.key or r.queue or r.saved or r.current)
            print("QA inserted while blocked", r.proposed, c.last_utterance, flush=True)
            assert r.proposed == ("go_board", "nod", "go_door", "go_screen", "wave", "return_origin")
            assert r.tour_offer.origin == origin
    c.dispatch_spoken_text("stop", keyboard=True)

    # A missing snapshot is not the same as a valid but obstructed room.
    c.dispatch_spoken_text("Visit the board then the screen", keyboard=True)
    c.dispatch_spoken_text("yes", keyboard=True)
    assert r.drive.key == "board" and r.queue == ["go_screen"]
    with patch("core.classroom_drive.read_furniture", return_value={}):
        for _ in range(24):
            tick(c, step)
            if not r.drive.key:
                break
        assert c.last_stop_reason == "classroom_sensor_fault"
        assert snapshot(c)["state"] == "Map unavailable"
        assert not (r.drive.key or r.queue or r.saved or r.current or r.proposed)
    for _ in range(24):
        tick(c, step)
    assert r.drive.map_valid and not (r.drive.key or r.queue or r.current or r.saved)
    print("QA map fault stopped the tour without automatic restart", flush=True)


def spatial_trip(c, step, recognise, say):
    """Independent ground truth from the supervisor, then a full spoken trip."""
    r = c.room
    seats = {k: v.getPosition()[:2] for k, v in r.drive.nodes.items() if k.startswith("chair_")}
    shelf = r.drive.nodes["shelf"].getPosition()[:2]
    expected = min(seats, key=lambda k: math.dist(seats[k], shelf))
    origin = tuple(c.gps.getValues()[:2])
    board = r.drive.nodes["board"].getPosition()[:2]
    places = {"board": board, "shelf": shelf}
    closer = min(places, key=lambda key: math.dist(origin, places[key]))
    c.dispatch_spoken_text("Between the bookshelf and the board, which is closer?", keyboard=True)
    assert r.mentioned == closer and not r.current and not r.proposed
    c.dispatch_spoken_text("Go to the closer one and nod", keyboard=True)
    assert r.proposed == ("go_" + closer, "nod")
    deadline = r.expires
    c.dispatch_spoken_text("Why did you choose that?", keyboard=True)
    assert "metres" in c.last_utterance and r.expires == deadline and not r.current
    c.dispatch_spoken_text("no", keyboard=True)
    assert not r.proposed and not r.drive.key
    print("QA comparison", closer, "explanation and decline passed", flush=True)
    for _ in range(350):
        tick(c, step)
        assert not r.drive.key and not r.current
        if c.robot.getTime() - c.last_robot_speech_time > c.robot_speech_suppression_duration_s + .12:
            break
    else:
        raise AssertionError("Comparison speech guard did not clear")
    prompt = "Could you go to the chair closest to where the books are kept and wave?"
    c.transcripts.put(recognise(prompt))
    for _ in range(4000):
        tick(c, step)
        assert not r.drive.key and not r.current
        if c.dialogue_pending_epoch is None:
            break
    print("QA grounded", expected, r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_" + expected, "wave") and r.spatial_offer[0].anchor == "shelf"
    say(8)
    assert math.dist(origin, c.gps.getValues()[:2]) < .04
    trace = []
    for _ in range(8000):
        tick(c, step)
        if r.current and (not trace or trace[-1] != r.current):
            trace.append(r.current)
        if not r.current and not r.queue and not c.action:
            break
    gap = math.dist(c.gps.getValues()[:2], seats[expected])
    print("QA arrival", trace, r.last_place, "seat distance", gap, flush=True)
    assert trace == ["go_" + expected, "wave"] and r.last_place == expected and .8 < gap < 1.3
    c.dispatch_spoken_text("Which student desk is farthest from the teacher's desk?", keyboard=True)
    desk = r.drive.nodes["desk"].getPosition()[:2]
    target = max((k for k in r.drive.nodes if k[0].isdigit()),
                 key=lambda k: math.dist(desk, r.drive.nodes[k].getPosition()[:2]))
    print("QA read-only", target, c.last_utterance, flush=True)
    assert r.mentioned == target and not (r.proposed or r.drive.key)
    c.dispatch_spoken_text("Face the one nearest to the door.", keyboard=True)
    assert r.proposed == ("face_1L",) and not r.drive.key
    c.dispatch_spoken_text("No", keyboard=True)
    assert not (r.proposed or r.drive.key or r.current)
    c.dispatch_spoken_text("Go to the desk nearest to the door", keyboard=True)
    assert r.proposed == ("go_1L",)
    c.dispatch_spoken_text("Yes", keyboard=True)
    for _ in range(45):
        tick(c, step)
    assert r.drive.key == "1L"
    c.dispatch_spoken_text("Actually, the one closest to the board instead", keyboard=True)
    print("QA switch", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_1R",) and not (r.drive.key or r.saved)
    c.dispatch_spoken_text("Yes", keyboard=True)
    for _ in range(6000):
        tick(c, step)
        assert r.drive.key != "1L"
        if not r.drive.key:
            break
    print("QA switched arrival", r.last_place, c.last_utterance, flush=True)
    assert r.last_place == "1R" and not (r.drive.key or r.queue or r.current)
    c.dispatch_spoken_text("Go to the seat closest to where you wash your hands", keyboard=True)
    for _ in range(2000):
        tick(c, step)
        assert not (r.proposed or r.drive.key or r.current)
        if c.dialogue_pending_epoch is None:
            break
    print("QA absent landmark", c.last_utterance, flush=True)
    assert c.dialogue_pending_epoch is None and "landmark" in c.last_utterance


def lesson_trip(c, step, *, return_first, spoken=None):
    """Change a live assignment and verify fresh evidence and both possible orders."""
    r = c.room

    def until(done, *, stationary=False):
        for _ in range(6000):
            tick(c, step)
            if stationary:
                assert not r.drive.key
            if done():
                return
        raise AssertionError((r.current, r.queue, c.last_utterance))

    r.handle("Go to the bookshelf")
    assert r.drive.key == "shelf"
    for _ in range(70):
        tick(c, step)
    assert r.drive.key == "shelf"
    question = (
        "Actually, forget about the bookshelf. Go somewhere where you can see the "
        "presentation better, read it and explain it to me when you come back."
        if return_first else
        "Forget about the bookshelf. Could you read the slide and explain it to me before returning?"
    )
    if spoken:
        turn, say = spoken
        assert c.robot.getTime() - c.last_robot_speech_time < c.robot_speech_suppression_duration_s
        c.transcripts.put(turn)
        tick(c, step)
        assert c.dialogue_pending_epoch is not None and r.last_place != "shelf"
    else:
        c.dispatch_spoken_text(question, keyboard=True)
    assert not r.drive.key and not r.saved
    until(lambda: c.dialogue_pending_epoch is None, stationary=True)
    tail = ("return_origin", "discuss_topic") if return_first else ("discuss_topic", "return_origin")
    print("QA trip proposal", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_screen", "inspect_slide", *tail)
    if spoken:
        say(8)
    origin = tuple(c.gps.getValues()[:2])
    if spoken:
        tick(c, step)
    else:
        c.dispatch_spoken_text("Yes", keyboard=True)
    assert r.drive.key == "screen"
    until(lambda: bool(r.topic))
    print("QA trip title", r.topic, flush=True)
    assert os.environ["QA_TITLE"].casefold() in r.topic.casefold()
    until(lambda: r.drive.key == "origin")
    print("QA trip return path", origin, r.drive.route, flush=True)
    assert bool(r.last_explanation) != return_first
    until(lambda: not r.drive.key)
    assert r.lesson_origin is None, "Return failed before arrival"
    if return_first:
        assert not r.last_explanation
        until(lambda: bool(r.last_explanation), stationary=True)
    error = return_error(c, origin, "reassigned", limit=.08)
    print("QA trip explanation", r.last_explanation, flush=True)
    assert "gravit" in r.last_explanation.casefold() and "can't physically move" not in r.last_explanation
    print("QA trip position error", error, flush=True)
    assert error < .08 and r.lesson_origin is None and not r.queue and not r.saved


def check_topic_change(c, speak, until):
    """Keep real camera evidence separate from a new, spoken topic."""
    from threading import Event
    from core.dialogue import ModelTurn

    r = c.room
    title, departure = r.topic, r.lesson_origin
    # Interrupt after the request bytes have reached the local connection.
    # The superseded question must never become context for the next turn.
    sent = Event()
    original = ModelTurn._response

    def mark_sent(*args, **kwargs):
        sent.set()
        return original(*args, **kwargs)

    abandoned = "Why do volcanoes erupt?"
    with patch.object(ModelTurn, "_response", mark_sent):
        speak(abandoned)
        until(sent.is_set, stationary=True)
        interrupted = c.active_inference
        assert interrupted is not None and c.dialogue_pending_epoch is not None
    checks = (
        ("Why is the sky blue?", ("blue", "scatter")),
        ("Can you say that more simply?", ("blue", "sky", "scatter")),
        ("Why is it red at sunset?", ("scatter", "longer path", "more atmosphere", "more air")),
        ("Could you give me another example?", ("light", "scatter", "sun", "red", "blue", "air")),
        ("How does a rainbow form?", ("light", "rain", "water", "droplet")),
        ("What did we just talk about?", ("light", "rain", "water", "droplet")),
    )
    durations = []
    for question, related in checks:
        before = c.last_utterance
        start = time.perf_counter()
        speak(question)
        if not durations:
            until(lambda: c.active_inference is not interrupted, stationary=True)
            print("QA cancelled worker freed", round(time.perf_counter() - start, 3), flush=True)
        until(lambda: c.dialogue_pending_epoch is None, stationary=True)
        durations.append(time.perf_counter() - start)
        answer = c.last_utterance.casefold()
        print("QA topic", question, round(durations[-1], 3), c.last_utterance, flush=True)
        assert not (r.proposed or r.queue or r.current or r.drive.key)
        assert title == r.topic and departure is r.lesson_origin
        assert all(abandoned != text for _, text in c.dialogue_history)
        assert before != c.last_utterance and "gravit" not in answer and "slide" not in answer
        assert any(term in answer for term in related), question
        if question == "Could you give me another example?":
            # A previously observed topic drift mentioned sunlight, but simply
            # replaced the discussion of atmospheric scattering with rainbows.
            assert "rainbow" not in answer and "?" not in answer, answer
            assert any(term in answer for term in ("scatter", "horizon", "sunrise", "sunset", "dawn", "dusk"))
        # A topic match alone missed a reversed explanation of low-angle sunlight.
        if any(word in answer for word in ("dawn", "sunrise", "sunset")):
            assert not any(error in answer for error in ("less atmosphere", "less air", "shorter path")), answer
    print("QA topic median to dispatch", round(statistics.median(durations), 3), flush=True)


def lesson_dialogue(c, step, *, return_first=False):
    """Interactive controller path with typed turns, fresh OCR and no microphone."""
    r = c.room
    origin = tuple(c.gps.getValues()[:2])

    def speak(text):
        c.dispatch_spoken_text(text, keyboard=True)

    def until(done, *, stationary=False):
        for _ in range(5000):
            tick(c, step)
            if stationary:
                assert not r.drive.key
            if done():
                return
        raise AssertionError((r.current, r.queue, c.last_utterance))

    speak("I am struggling with today's lecture, could you help me?")
    until(lambda: c.dialogue_pending_epoch is None, stationary=True)
    print("QA lesson proposal", r.proposed, c.last_utterance, flush=True)
    assert r.proposed == ("go_screen", "inspect_slide")
    speak("Yeah, go ahead")
    until(lambda: bool(r.topic))
    print("QA read", r.topic, flush=True)
    assert os.environ["QA_TITLE"].casefold() in r.topic.casefold()
    speak("Yes please")
    until(lambda: c.dialogue_pending_epoch is None, stationary=True)
    first = r.last_explanation
    print("QA explanation", first, flush=True)
    assert first
    if os.environ["QA_SUITE"] == "conversation":
        check_topic_change(c, speak, until)
        return
    speak("Come back to me and give me an everyday example.")
    until(lambda: c.dialogue_pending_epoch is None, stationary=True)
    print("QA lesson reverse order", r.proposed, flush=True)
    assert r.proposed == ("return_origin", "discuss_topic")
    if not return_first:
        speak("No")
        assert not r.proposed and not r.drive.key
        speak("Actually, explain it more simply and come back here.")
        until(lambda: c.dialogue_pending_epoch is None, stationary=True)
        print("QA lesson follow-up", r.proposed, c.last_utterance, flush=True)
        assert r.proposed == ("discuss_topic", "return_origin")
    speak("Yes")
    if not return_first:
        until(lambda: r.last_explanation != first, stationary=True)
        print("QA simpler", r.last_explanation, flush=True)
    until(lambda: r.drive.key == "origin")
    until(lambda: not r.drive.key)
    error = return_error(c, origin, "lesson", limit=.08)
    print("QA lesson return error", error, flush=True)
    if return_first:
        assert r.last_explanation == first
        until(lambda: r.last_explanation != first, stationary=True)
        print("QA example after returning", r.last_explanation, flush=True)
        example = r.last_explanation.strip()
        assert len(example.split()) >= 5 and "?" not in example, "Expected an illustration after the return"
        assert example.casefold().rstrip(".!") not in first.casefold(), "Repeated part of the original answer"
    assert error < .08 and not r.queue and r.lesson_origin is None


class InterruptionProbe:
    """Keep only numeric observations for one synthetic turn, never its audio or text."""

    def __init__(self, case, *, changing_route=False):
        self.row = {"case": case}
        self.changing_route = changing_route
        self.started = time.monotonic()
        self.cue = self.recognised = self.last_voiced = self.brake = None
        self.stable = 0

    def interrupted(self, event):
        if "hush_event" in self.row:
            return
        now = time.monotonic()
        self.row.update(hush_event=event, input_to_hush_s=round(now - self.started, 4))
        if event == "quiet_for_address" and self.cue is not None:
            self.row["cue_to_hush_s"] = round(now - self.cue, 4)

    def braking(self, now, speed):
        if not self.changing_route or self.recognised is None or self.brake is not None:
            return
        self.brake = self.last_sample = now
        wall = time.monotonic()
        self.row.update(recognition_to_brake_s=round(wall - self.recognised, 4),
                        speed_at_brake_rad_s=round(speed, 4))
        if self.last_voiced is not None:
            self.row["voice_to_brake_s"] = round(wall - self.last_voiced, 4)

    def sample(self, now, speed):
        if self.brake is None or now <= self.last_sample or "brake_to_still_sim_s" in self.row:
            return
        # Wheel speed is sampled before voice dispatch. Count only newer ticks.
        self.last_sample = now
        self.stable = self.stable + 1 if math.isfinite(speed) and abs(speed) <= .05 else 0
        if self.stable >= 3:
            wall = time.monotonic()
            self.row.update(brake_to_still_sim_s=round(now - self.brake, 4),
                            recognition_to_still_s=round(wall - self.recognised, 4))
            if self.last_voiced is not None:
                self.row["voice_to_still_s"] = round(wall - self.last_voiced, 4)


def voice_latency(c, step, path, model, folder):
    """Pace synthetic PCM through the interactive recogniser and measure Webots playback."""
    from threading import Thread
    from core.classroom_plan import room_count_query
    from core.experiment import frames, synthesise
    from core.microphone import VoskMicrophone
    from core.voice_activity import FRAME_BYTES, SAMPLE_RATE

    turns = (
        ("What is gravity?", False),
        ("How many chairs are in this room?", False),
        ("Hey robot, could you tell me how many chairs are in this room?", True),
        ("Stop", True),
    )
    replacement = "Hey robot, could you go to the door instead of the bookshelf?"
    redirect = "Actually, go to the bookshelf instead."
    voice, clips = synthesise([*(q for q, _ in turns), replacement, redirect, "Yes"])
    print("QA synthetic voice", voice, flush=True)
    results, observations = [], []
    probe = None
    log, tracks = c.log, c.tracks

    def observe_tracks(left, right):
        tracks(left, right)
        if probe and left == right == 0 and not c.room.drive.key:
            probe.braking(c.robot.getTime(), c.current_wheel_speed)

    def record(command, outcome, **fields):
        if command == "spoken_text" and outcome == "ignored_during_robot_speech":
            print("QA echo guard ignored the turn", flush=True)
        if command == "voice_latency":
            results.append(fields)
            if probe is not None and "anchor" not in probe.row:
                probe.row.update(fields)
        if probe and command == "voice_output" and outcome in {"quiet_for_address", "interrupted"}:
            probe.interrupted(outcome)
        log(command, outcome, **fields)

    c.log, c.tracks = record, observe_tracks

    def address(cue):
        if probe is not None:
            probe.cue = cue.captured_at
        c.transcripts.put(cue)

    def transmit(timing):
        from core.free_speech import SpeechTurn
        if probe is not None and probe.recognised is None:
            probe.recognised = timing.recognised_at
            if timing.endpoint_at is not None:
                probe.last_voiced = timing.last_voiced_at
        value = timing.transcript
        print("QA decoded (synthetic)", value.text if isinstance(value, SpeechTurn) else value, flush=True)
        c.transcripts.put(timing)

    mic = VoskMicrophone(path, transmit, print, stop_assist=True,
                         free_speech_root=Path(os.environ["QA_ROOT"]), time_responses=True,
                         read_only_query=room_count_query, on_address=address)
    mic.prepare_decoder(model)
    assert mic.second_pass
    mic.second_pass.start()

    def until(predicate, seconds):
        deadline = time.monotonic() + seconds
        while not predicate() and time.monotonic() < deadline:
            tick(c, step)
            if probe is not None:
                probe.sample(c.robot.getTime(), c.current_wheel_speed)
        return bool(predicate())

    def feed(clip):
        deadline = time.monotonic()
        for frame in frames(clip):
            deadline += FRAME_BYTES / (2 * SAMPLE_RATE)
            time.sleep(max(0, deadline - time.monotonic()))
            mic.feed_frame(frame)

    def begin(case, prompt, *, changing_route=False):
        nonlocal probe
        probe = InterruptionProbe(case, changing_route=changing_route)
        observations.append(probe.row)
        worker = Thread(target=feed, args=(clips[prompt],), daemon=True)
        worker.start()
        return worker

    def finish_change():
        nonlocal probe
        assert until(lambda: "brake_to_still_sim_s" in probe.row, 2), "Wheels did not settle"
        assert not c.room.drive.key and c.room.proposed, "Changed route moved before approval"
        print("QA interruption", probe.row, flush=True)
        probe = None

    try:
        assert until(lambda: mic.second_pass.ready, 60), "Whisper startup"
        for i, (q, overlapping) in enumerate(turns):
            if i:
                assert until(lambda: c.robot.getTime() - c.last_robot_speech_time >
                             c.robot_speech_suppression_duration_s + .4, 25), "Speech guard did not clear"
            if overlapping:
                c.say("The Earth rotates once a day, moving different parts of its surface into "
                      "sunlight and into darkness. As the planet rotates, the Sun appears to "
                      "rise in the east and set in the west. This explains the cycle of day and night.")
                assert until(lambda: c.last_speaker_playback_state, 4), "Prior speech did not begin"
            start_count = len(results)
            worker = begin(("gravity", "count", "count_overlap", "stop_overlap")[i], q)
            received = until(lambda: len(results) > start_count, 65)
            worker.join(timeout=2)
            print("QA latency", i, "overlap" if overlapping else "quiet",
                  results[-1] if received else "missed", c.last_utterance, flush=True)
            assert received and not worker.is_alive() and "anchor" in probe.row
            if i == 0:
                assert "gravity" in c.last_utterance.casefold()
            if i in (1, 2):
                assert "16 chairs" in c.last_utterance
                assert results[-1]["turn_to_dispatch_s"] < .5
            if i == 2:
                assert "hush_event" in probe.row
            if i == 3:
                assert c.last_utterance == "Stopped."
            probe = None

        assert until(lambda: c.robot.getTime() - c.last_robot_speech_time >
                     c.robot_speech_suppression_duration_s + .4, 10)
        c.dispatch_spoken_text("Visit the bookshelf then the board and wave and come back", keyboard=True)
        c.dispatch_spoken_text("Yes", keyboard=True)
        assert c.room.queue == ["go_board", "wave", "return_origin"]
        assert c.room.drive.key == "shelf"
        start_count = len(results)
        worker = begin("outward_change", replacement, changing_route=True)
        assert until(lambda: bool(c.room.proposed), 40), "No replacement proposal"
        worker.join(timeout=2)
        print("QA replacement", c.room.proposed, c.room.drive.key, flush=True)
        assert c.room.proposed == ("go_door",) and not c.room.drive.key and not c.room.saved
        assert not (c.room.queue or c.room.current or c.room.tour)
        assert until(lambda: len(results) > start_count, 5), "Replacement prompt did not play"
        print("QA replacement prompt timing", results[-1], flush=True)
        finish_change()
        assert until(lambda: c.robot.getTime() - c.last_robot_speech_time >
                     c.robot_speech_suppression_duration_s + .4, 10)
        worker = Thread(target=feed, args=(clips["Yes"],), daemon=True)
        worker.start()
        assert until(lambda: c.room.drive.key == "door", 8), "Unheard confirmation"
        worker.join(timeout=2)
        assert until(lambda: c.room.last_place == "door", 60), "Did not reach the new goal"
        print("QA replacement arrived", c.room.last_place, flush=True)

        # A second full utterance starts during the return announcement. This
        # time there is no wake word and the operator declines the replacement.
        c.dispatch_spoken_text("Visit the screen and come back", keyboard=True)
        c.dispatch_spoken_text("Yes", keyboard=True)
        assert until(lambda: c.room.drive.key == "origin", 55), "Return never began"
        start_count = len(results)
        worker = begin("return_change", redirect, changing_route=True)
        assert until(lambda: bool(c.room.proposed), 15), "No transition out of the return leg"
        worker.join(timeout=2)
        assert c.room.proposed == ("go_shelf",) and not (c.room.queue or c.room.drive.key or c.room.saved)
        assert until(lambda: len(results) > start_count, 5), "Missing redirect speech"
        print("QA changed on return", c.room.proposed, results[-1], flush=True)
        finish_change()
        c.dispatch_spoken_text("No", keyboard=True)
        c.dispatch_spoken_text("Resume", keyboard=True)
        assert not (c.room.current or c.room.drive.key or c.room.proposed or c.room.saved)
    finally:
        mic.stop()
        c.log, c.tracks = log, tracks
        (folder / "latency.json").write_text(json.dumps(observations, indent=2, allow_nan=False),
                                             encoding="utf8")


def run(Controller, step, folder):
    # Webots can stop forwarding controller output as soon as simulationQuit
    # is called. Flush directly to the isolated run directory on every line.
    with (folder / "checks.log").open("x", encoding="utf8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            run_checks(Controller, step, folder)


def run_checks(Controller, step, folder):
    from core.speech_robustness import decode, synthesise
    from vosk import Model, SetLogLevel

    os.environ.pop("TULPAR_VOSK_MODEL", None)
    os.environ.pop("TULPAR_EVALUATION", None)
    os.environ["TULPAR_AUTO_DEMO"] = "0"
    # The latency suite launches the same preload as START-AKTOBE.cmd. Do not
    # delay the question to wait for it. Other suites isolate their work.
    preload = nullcontext() if os.environ["QA_SUITE"] == "latency" else patch("__main__.warm_local_dialogue")
    with preload, patch.object(Controller, "say"):
        c = Controller()
    c.qa_returns = []
    try:
        if not __debug__:
            raise RuntimeError("The Webots Python interpreter must enable assertions.")
        assert c.aktobe and not c.voice_input_active
        if os.environ["QA_SUITE"] == "robot":
            from robot_review import review
            review(c, step, folder, tick)
            print("QA PASSED", flush=True)
            c.robot.simulationQuit(0)
            return
        SetLogLevel(-1)
        path = Path(os.environ["QA_MODEL"])
        if os.environ["QA_SUITE"] == "acoustic":
            from acoustic_check import run_acoustic
            run_acoustic(c, step, path, tick, folder)
            print("QA PASSED", flush=True)
            c.robot.simulationQuit(0)
            return
        model = Model(str(path))
        if os.environ["QA_SUITE"] in {"soak", "active", "active-smoke"}:
            from endurance import exercise, exercise_routes
            if os.environ["QA_SUITE"] == "soak":
                exercise(c, step, path, model, folder, tick)
            else:
                exercise_routes(c, step, path, model, folder, tick,
                                smoke=os.environ["QA_SUITE"] == "active-smoke")
            print("QA PASSED", flush=True)
            c.robot.simulationQuit(0)
            return
        turns = []
        if prompts := fixture_phrases(os.environ["QA_SUITE"]):
            voice, clips = synthesise(prompts)
            turns = [decode("stop_assist", model, path, clips[q]) if q in clips else [] for q in PHRASES]
            print("QA synthetic voice", voice, turns, flush=True)

        def wait(count):
            for _ in range(count):
                tick(c, step)

        def say(index):
            # Input has already traversed the synthetic VAD/ASR chain. Wait for
            # the same echo guard as in interactive operation, except for safety.
            if index not in (3, 6):
                for _ in range(1800):
                    if c.last_robot_speech_time is None or (
                        c.robot.getTime() - c.last_robot_speech_time >
                        c.robot_speech_suppression_duration_s + .12
                    ):
                        break
                    tick(c, step)
                else:
                    raise AssertionError("Speech echo guard did not clear")
            assert len(turns[index]) == 1, index
            c.transcripts.put(turns[index][0])

        wait(24)
        if os.environ["QA_SUITE"] == "latency":
            voice_latency(c, step, path, model, folder)
        elif os.environ["QA_SUITE"] in {"relative", "tour", "spatial", "free", "trip_voice"}:
            suite = os.environ["QA_SUITE"]
            with synthetic_turns(path, model) as recognise:
                if suite == "trip_voice":
                    prompt = "Forget about the bookshelf, read the slide and explain it after you come back."
                    lesson_trip(c, step, return_first=True, spoken=(recognise(prompt), say))
                else:
                    check = {"relative": relative_trip, "tour": tour_trip,
                             "spatial": spatial_trip, "free": free_speech}[suite]
                    check(c, step, recognise, say)
        elif os.environ["QA_SUITE"] in {"trip", "trip_reverse"}:
            lesson_trip(c, step, return_first=os.environ["QA_SUITE"] == "trip")
        elif os.environ["QA_SUITE"] in {"lesson", "lesson_reverse", "conversation"}:
            lesson_dialogue(c, step, return_first=os.environ["QA_SUITE"] == "lesson_reverse")
        elif os.environ["QA_SUITE"] in {"roundtrip", "memory", "board", "desk"}:
            roundtrip(c, step, say, folder, os.environ["QA_SUITE"])
        elif os.environ["QA_SUITE"] == "panel":
            paired(c, step, say, folder)
        elif os.environ["QA_SUITE"] == "slide":
            # This optional diagnostic contains only the virtual RGB frame.
            request = c.room.request

            def observe(text, frame=None, **kwargs):
                if frame and os.getenv("QA_CAMERA") == "1":
                    from core.classroom import encode_camera
                    (folder / "synthetic-frame.png").write_bytes(encode_camera(*frame))
                return request(text, frame, **kwargs)

            c.room.request = observe
            say(7)
            wait(2)
            assert c.room.proposed == ("go_screen", "inspect_slide") and not c.room.drive.key
            say(8)
            wait(2)
            assert c.room.drive.key == "screen"
            captured = False
            for _ in range(1200):
                tick(c, step)
                if c.room.waiting_image:
                    captured = True
                if c.room.topic or (captured and not c.room.waiting_image):
                    break
            print("QA heading", c.room.topic, c.last_utterance, flush=True)
            assert os.environ["QA_TITLE"].casefold() in c.room.topic.casefold()
            assert abs(c.camera.getFov() - 1.95) < .001
        else:
            r = c.room
            seat = r.drive.nodes["chair_1L_1"].getField("translation")
            height = seat.getSFVec3f()[2]
            seat.setSFVec3f([-1.3, -.39, height])
            wait(35)
            say(1)
            wait(2)
            assert r.mentioned == "chair_1L_1"
            say(2)
            wait(44)
            assert r.drive.key == "chair_1L_1"
            seat.setSFVec3f([-1.84, .1, height])
            wait(18)
            assert r.drive.replans >= 1
            say(3)
            wait(4)
            assert not r.drive.key and r.saved
            say(4)
            wait(3)
            assert r.drive.key == "chair_1L_1"
            for _ in range(1100):
                tick(c, step)
                if c.action == "wave":
                    break
            assert r.last_place == "chair_1L_1" and c.action == "wave"
            print("QA approach", r.last_place, c.gps.getValues(), flush=True)
            wait(84)
            say(5)
            wait(2)
            assert not r.drive.key and not r.proposed and "occupied" in c.last_utterance
            say(2)
            wait(3)
            assert r.drive.key
            say(6)
            wait(3)
            assert not r.drive.key and not r.queue
        if c.qa_returns:
            (folder / "returns.json").write_text(json.dumps(c.qa_returns, indent=2, allow_nan=False),
                                                 encoding="utf8")
        print("QA PASSED", flush=True)
        c.robot.simulationQuit(0)
    except BaseException:
        import traceback
        print(traceback.format_exc(), flush=True)
        c.robot.simulationQuit(1)
    finally:
        c.instruments.close()
        c.robot.step(step)


def check_manifest(root, folder, suite, mode, model):
    """Describe the isolated copy before Webots mutates it. Omit local paths and URLs."""

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        changed = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "controllers", "core", "worlds",
             "protos", "scenarios", "tools/classroom_checks.py"], cwd=root))
    except (OSError, subprocess.CalledProcessError):
        revision = changed = None
    # Fingerprint the files that Webots actually receives, including any suite
    # overrides. Do not inventory the operator's home directory or model cache.
    scene = folder / "worlds/tulpar_aktobe.wbt"
    files = {scene.relative_to(folder).as_posix(): digest(scene)}
    for subdir, extensions in (
        ("core", {".py", ".html", ".ps1"}),
        ("controllers", {".py", ".html", ".ps1"}),
        ("protos", {".proto", ".obj", ".png", ".jpg"}),
        ("scenarios", {".csv"}),
    ):
        for path in sorted((folder / subdir).rglob("*")):
            if path.suffix.lower() in extensions and path.is_file():
                files[path.relative_to(folder).as_posix()] = digest(path)
    frozen = json.dumps(files, sort_keys=True).encode("utf8")
    short_model = root / "voice-models/whisper-base.en/model.bin"
    return {
        "suite": suite, "mode": mode, "revision": revision, "sources_modified": changed,
        "bundle_sha256": hashlib.sha256(frozen).hexdigest(),
        "source_sha256": files, "microphone": suite == "acoustic", "vosk": model.name,
        "short_voice_available": not os.getenv("TULPAR_WHISPER_MODEL") and short_model.is_file(),
        "backend": os.getenv("TULPAR_LLM_BACKEND", "ollama"),
        "ollama_model": os.getenv("TULPAR_OLLAMA_MODEL", "qwen3:4b"),
        "vision_model": os.getenv("TULPAR_VISION_MODEL", "qwen2.5vl:3b"),
        "paced_audio": suite == "latency",
        "dialogue_preload": suite == "latency",
        "panel_order": CONDITIONS if suite == "panel" else None,
    }


def main(suite, *, folder=None, speaker_mic=False, acoustic_profile="standard"):
    if suite not in (*SUITES, "robot", "soak", "active", "active-smoke") and not (suite == "acoustic" and speaker_mic):
        raise ValueError("Unknown classroom check")
    if acoustic_profile not in {"standard", "clear"} or (suite != "acoustic" and acoustic_profile != "standard"):
        raise ValueError("Invalid acoustic test profile")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE", "") not in ("", "0"):
        raise SystemExit("Run classroom checks with Python assertions enabled.")
    root = Path(__file__).resolve().parents[1]
    model = Path(os.getenv("TULPAR_VOSK_MODEL") or root / "voice-models/vosk-model-small-en-us-0.15")
    if not model.is_dir():
        raise SystemExit("Set TULPAR_VOSK_MODEL to a local English Vosk model.")
    if folder is None:
        folder = root / ".tmp" / ("check-" + suite + "-" + uuid4().hex[:7])
    print(folder, flush=True)
    for name in ("controllers", "core", "worlds", "protos", "scenarios"):
        shutil.copytree(root / name, folder / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.wbproj"))
    controller = folder / "controllers/tulpar_controller/tulpar_controller.py"
    shutil.copyfile(__file__, controller.with_name("classroom_checks.py"))
    if suite == "robot":
        shutil.copyfile(root / "tools/robot_review.py", controller.with_name("robot_review.py"))
    if suite == "acoustic":
        shutil.copyfile(root / "tools/acoustic_check.py", controller.with_name("acoustic_check.py"))
    if suite in {"soak", "active", "active-smoke"}:
        shutil.copyfile(root / "tools/endurance.py", controller.with_name("endurance.py"))
    original = controller.read_text(encoding="utf8")
    start = original.index('if __name__ == "__main__":')
    controller.write_text(original[:start] + 'from classroom_checks import run\n'
                          'run(TulparController, TIME_STEP, PROJECT_ROOT)\n', encoding="utf8")
    if suite == "alternate":
        screen = folder / "protos/AktobeScreen.proto"
        screen.write_text(screen.read_text(encoding="utf8").replace("lecture.png", "notes.png"),
                          encoding="utf8")
    home = Path(os.environ.get("WEBOTS_HOME", r"C:\Program Files\Webots"))
    env = dict(os.environ, QA_MODEL=str(model.resolve()), QA_ROOT=str(root), WEBOTS_HOME=str(home),
               QA_TITLE="Circular orbits" if suite == "alternate" else "Gravitation",
               QA_SUITE="slide" if suite == "alternate" else suite)
    mode = execution_mode(suite)
    manifest = check_manifest(root, folder, suite, mode, model)
    if suite == "acoustic":
        manifest["acoustic_profile"] = acoustic_profile
        env["QA_ACOUSTIC_PROFILE"] = acoustic_profile
    env.pop("TULPAR_LAUNCH_PRELOAD", None)
    launch_preload = suite == "latency" and manifest["backend"].strip().lower() == "ollama"
    manifest["launcher_preload"] = launch_preload
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    cmd = [str(home / "msys64/mingw64/bin/webots.exe"), "--minimize", "--batch",
           "--mode=" + mode, "--port=1241", "--stdout", "--stderr",
           str(folder / "worlds/tulpar_aktobe.wbt")]
    preloader = None
    if launch_preload:
        preloader = subprocess.Popen([sys.executable, "-B", "-m", "core.preload"], cwd=folder,
                                     env=env.copy(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        env["TULPAR_LAUNCH_PRELOAD"] = "1"
    try:
        result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf8", errors="replace", timeout=4020 if suite in {"soak", "active"} else 240)
    except subprocess.TimeoutExpired as error:
        (folder / "webots.log").write_bytes(error.stdout or b"")
        (folder / "outcome.json").write_text(
            json.dumps({"passed": False, "timeout_s": error.timeout}), encoding="utf8")
        raise
    finally:
        if preloader is not None and preloader.poll() is None:
            preloader.terminate()
            preloader.wait(timeout=5)
    (folder / "webots.log").write_text(result.stdout, encoding="utf8")
    log = folder / "checks.log"
    evidence = log.read_text(encoding="utf8", errors="replace") if log.is_file() else ""
    print("\n".join(line for line in evidence.splitlines() if line.startswith("QA ")))
    # A malformed visual field can otherwise be skipped by Webots even
    # when the controller completes its entire encoder checklist.
    errors = sum(line.lstrip().startswith("ERROR:") for line in result.stdout.splitlines())
    passed = result.returncode == 0 and evidence.splitlines().count("QA PASSED") == 1 and not errors
    outcome = {"passed": passed, "exit_code": result.returncode}
    if errors:
        outcome["webots_errors"] = errors
    if preloader is not None:
        outcome["preload_exit_code"] = preloader.returncode
        passed = outcome["passed"] = passed and preloader.returncode == 0
    (folder / "outcome.json").write_text(json.dumps(outcome), encoding="utf8")
    if not passed:
        print(result.stdout[-1400:])
        print(evidence[-1400:])
        raise SystemExit("Check failed or missing completion marker.")


def campaign_summary(folder, suites):
    """Read only synthetic test outcomes. Missing evidence never counts as a pass."""
    results, issues = [], []
    configuration = None
    for name in suites:
        run = folder / name
        row = {"suite": name, "status": "missing", "clarification": False}
        results.append(row)
        if not (run / "manifest.json").is_file():
            continue
        meta = json.loads((run / "manifest.json").read_text(encoding="utf8"))
        files = meta["source_sha256"]
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if meta["suite"] != name or meta["microphone"] is not False or digest != meta["bundle_sha256"]:
            raise ValueError(f"Invalid {name} manifest")
        if (meta["mode"] != execution_mode(name) or meta["paced_audio"] != (name == "latency")
                or meta["panel_order"] != (list(CONDITIONS) if name == "panel" else None)):
            issues.append(f"{name} has unexpected timing or panel settings")
        # The original campaigns predate this field. Preserve their summaries
        # and distinguish them from a run that requested interactive preload.
        if "dialogue_preload" in meta:
            row["dialogue_preload"] = meta["dialogue_preload"]
            if meta["dialogue_preload"] is not (name == "latency"):
                issues.append(f"{name} has unexpected dialogue preload settings")
        if "launcher_preload" in meta:
            expected_launch = name == "latency" and meta["backend"].strip().lower() == "ollama"
            if meta["launcher_preload"] is not expected_launch:
                issues.append(f"{name} has unexpected launcher settings")
            row["launcher_preload"] = meta["launcher_preload"]
        row.update(mode=meta["mode"], bundle_sha256=digest)
        settings = {k: meta[k] for k in ("revision", "sources_modified", "vosk", "backend",
                                         "ollama_model", "vision_model")}
        # Only the alternate slide may differ in the isolated copy.
        if configuration is None:
            configuration, reference, first = settings, files, name
        different = {k for k in set(reference) | set(files) if reference.get(k) != files.get(k)}
        expected = {"protos/AktobeScreen.proto"} if (first == "alternate") != (name == "alternate") else set()
        if settings != configuration or different != expected:
            issues.append(f"{name} differs from the planned configuration")
        if not (run / "outcome.json").is_file():
            continue
        outcome = json.loads((run / "outcome.json").read_text(encoding="utf8"))
        preload_ok = not meta.get("launcher_preload") or outcome.get("preload_exit_code") == 0
        if meta.get("launcher_preload"):
            row["preload_ok"] = preload_ok
        log = run / "checks.log"
        lines = log.read_text(encoding="utf8", errors="replace").splitlines() if log.is_file() else []
        row["clarification"] = "QA clarified with a fresh full utterance" in lines
        if "timeout_s" in outcome:
            row["status"] = "timeout"
        elif (outcome.get("passed") is True and outcome.get("exit_code") == 0 and preload_ok
              and lines.count("QA PASSED") == 1):
            row["status"] = "passed"
        else:
            row["status"] = "failed"
    passed = sum(r["status"] == "passed" for r in results)
    return dict(planned=len(results), passed=passed, configuration=configuration, issues=issues,
                verified=bool(results) and passed == len(results) and not issues, results=results)


def run_campaign(root, suites=SUITES):
    if not suites or len(set(suites)) != len(suites) or not set(suites) <= set(SUITES):
        raise ValueError("Expected distinct named classroom checks")
    folder = root / ".tmp" / ("classroom-" + uuid4().hex[:10])
    folder.mkdir(parents=True)
    plan = dict(suites=suites, microphone=False, sequential=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    print("Classroom checks", folder, flush=True)
    for name in suites:
        try:
            main(name, folder=folder / name)
        except (subprocess.TimeoutExpired, SystemExit):
            if not (folder / name / "outcome.json").exists():
                raise
        finally:
            summary = campaign_summary(folder, suites)
            (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
            print(f"After {name} · {summary['passed']}/{summary['planned']} passed.", flush=True)
    if not summary["verified"]:
        raise SystemExit("Some checks failed or their configurations differ. See summary.json.")
    return folder


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", nargs="+", choices=(*SUITES, "all", "robot", "soak", "active", "active-smoke"))
    selected = parser.parse_args().suite
    if selected == ["all"]:
        run_campaign(Path(__file__).resolve().parents[1])
    elif "all" in selected:
        parser.error("Use all by itself or specify individual suite names.")
    elif set(selected).intersection({"robot", "soak", "active", "active-smoke"}) and len(selected) != 1:
        parser.error("Run each optional motion or endurance check separately.")
    elif len(selected) == 1:
        main(selected[0])
    else:
        run_campaign(Path(__file__).resolve().parents[1], selected)
