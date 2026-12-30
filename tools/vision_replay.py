"""Replay only Webots QA frames. Run with python -m tools.vision_replay CAMPAIGN.

Test-only reference text belongs here, outside the robot. No microphone,
Ollama server, camera hardware or ground-truth image enters the reader.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from threading import Event
from time import perf_counter, sleep
from unittest.mock import patch

from core import visual_text
from core.dialogue import DialogueError, ModelTurn


CASES = (
    ("slide", "frame", "Gravitation"),
    ("alternate", "frame", "Circular orbits"),
    ("memory", "shelf", "TELEPHONE"),
    ("memory", "screen", "Gravitation"),
    ("board", "board", "Circular orbits"),
    ("desk", "desk", "HERIOT-WATT UNIVERSITY"),
    ("roundtrip", "shelf", "TELEPHONE"),
)


def _camera_frame(im):
    return im.shape[1], im.shape[0], im.tobytes()


def _interrupt(frame):
    """Observe the native process start and interrupt the real blocking pipe."""
    entered = Event()
    children = []
    turn = ModelTurn()
    communicate = visual_text._communicate

    def observed(child, data, timeout):
        children.append(child)
        entered.set()
        return communicate(child, data, timeout)

    def inspect():
        with turn.active():
            return visual_text.read_panel(frame)

    with patch.object(visual_text, "_communicate", observed), ThreadPoolExecutor(1) as pool:
        task = pool.submit(inspect)
        if not entered.wait(5):
            turn.cancel()
            raise RuntimeError("Native OCR did not start")
        # Allow the native worker to get into communicate(), rather than
        # testing only the race between process creation and the first write.
        sleep(.075)
        if task.done() or children[0].poll() is not None:
            raise RuntimeError("OCR completed before the interruption")
        start = perf_counter()
        turn.cancel()
        try:
            task.result(timeout=2)
        except DialogueError as exc:
            if "cancelled" not in str(exc):
                raise
        else:
            raise RuntimeError("A cancelled inspection published a result")
        elapsed = perf_counter() - start
        if len(children) != 1 or children[0].poll() is None:
            raise RuntimeError("OCR child still running")
    return round(elapsed, 4)


def replay(folder):
    if not visual_text.panel_reader_available():
        raise RuntimeError("Install the vision extra and English OCR on Windows")
    import cv2 as cv
    import numpy as np

    def frame(suite, label):
        path = folder / suite
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))
        if manifest["microphone"] is not False or manifest["suite"] != suite:
            raise ValueError("Expected synthetic Webots QA input")
        name = path / ("synthetic-" + label + ".png")
        picture = cv.imread(str(name), cv.IMREAD_COLOR)
        if picture is None:
            raise ValueError("Replay needs QA_CAMERA=1 frames")
        return cv.cvtColor(picture, cv.COLOR_BGR2BGRA)

    first = frame("slide", "frame")
    cancelled = _interrupt(_camera_frame(first))
    rows = []
    for suite, label, expected in CASES:
        pixels = _camera_frame(frame(suite, label))
        start = perf_counter()
        reading = visual_text.read_panel(pixels)
        duration = perf_counter() - start
        rows.append(dict(suite=suite, view=label, expected=expected, actual=reading.text,
                         match=reading.text.casefold() == expected.casefold(), context=reading.context,
                         wall_s=round(duration, 4), bgra_sha256=hashlib.sha256(pixels[-1]).hexdigest()))
    # Add a title absent from all course materials and a degraded version. No
    # camera reference is consulted by the recogniser, including for this card.
    card = np.zeros_like(first)
    card[:, :, 3] = 255
    cv.rectangle(card, (105, 95), (535, 265), (230, 230, 230, 255), -1)
    cv.putText(card, "Tidal energy", (165, 189), cv.FONT_HERSHEY_SIMPLEX, 1.45,
               (31, 31, 31, 255), 3, cv.LINE_AA)
    unfamiliar = visual_text.read_panel(_camera_frame(card))
    blank = visual_text.read_panel(_camera_frame(np.zeros_like(first)))
    blurred = cv.resize(cv.resize(card, (15, 10), interpolation=cv.INTER_AREA),
                        (card.shape[1], card.shape[0]), interpolation=cv.INTER_CUBIC)
    unreadable = visual_text.read_panel(_camera_frame(blurred))
    passed = (all(row["match"] for row in rows) and blank.blank and not unreadable.text
              and unfamiliar.text.casefold() == "tidal energy" and cancelled < 1.0)
    return dict(passed=passed, microphone=False, native_cancel_s=cancelled,
                native_child_exited=True, next_read_ok=rows[0]["match"],
                camera_readings=rows, camera_median_s=statistics.median(row["wall_s"] for row in rows),
                independent_card=unfamiliar.text, blank_rejected=blank.blank,
                unreadable_rejected=not unreadable.text,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 cwd=Path(__file__).resolve().parent, text=True).strip(),
                reader_sha256=hashlib.sha256(Path(visual_text.__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = replay(args.campaign)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(data + "\n", encoding="utf8")
    print(data)
    if not report["passed"]:
        raise SystemExit("Camera replay failed. See the separate measurements.")


if __name__ == "__main__":
    main()
