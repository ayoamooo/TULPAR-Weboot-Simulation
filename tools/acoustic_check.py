"""Opt-in speaker-to-microphone check, separate from the synthetic D1 trials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import time


CASES = (
    ("count", "How many chairs are in this room?"),
    ("question", "What is gravity?"),
    ("interrupt", "Hey robot, how many chairs are in this room?"),
    ("stop", "Stop"),
)
EXPLANATION = ("Earth rotates around its axis while orbiting the Sun. This motion brings "
               "different parts of its surface into daylight and darkness throughout the day.")


def matches(case, value):
    """Only forward a recognised test question or Stop. Never act on ambient speech."""
    from core.classroom_plan import clean
    from core.command_policy import strip_conversation_wake_word
    from core.free_speech import SpeechTurn
    from core.speech_timing import TimedTranscript

    if not isinstance(value, TimedTranscript):
        return False
    heard = value.transcript
    text = heard.text if isinstance(heard, SpeechTurn) else heard
    if not isinstance(text, str):
        return False
    if case == "interrupt":
        text = strip_conversation_wake_word(text)
        if not text:
            return False
        case = "count"
    return case in dict(CASES) and clean(text) == clean(dict(CASES)[case])


def run_acoustic(c, step, path, tick, folder):
    import numpy as np
    import sounddevice as sd
    from core.classroom_plan import room_count_query
    from core.dialogue import warm_local_dialogue
    from core.experiment import synthesise
    from core.microphone import VoskMicrophone

    _, clips = synthesise(prompt for _, prompt in CASES)
    warm_local_dialogue()
    received, errors = Queue(), Queue()
    listener = VoskMicrophone(path, received.put, errors.put, stop_assist=True,
                              free_speech_root=Path(os.environ["QA_ROOT"]),
                              time_responses=True, read_only_query=room_count_query,
                              on_address=c.transcripts.put)
    results, interruptions, rows = [], [], []
    log = c.log

    def record(command, outcome, **fields):
        if command == "voice_latency":
            results.append(fields)
        if (command, outcome) == ("voice_output", "interrupted"):
            interruptions.append(True)
        log(command, outcome, **fields)

    def until(ready, limit):
        end = time.monotonic() + limit
        while not ready() and time.monotonic() < end:
            tick(c, step)
            if not errors.empty():
                raise RuntimeError("Microphone reported a stream error")
        return ready()

    c.log = record
    try:
        listener.start()
        if listener.second_pass:
            assert until(lambda: listener.second_pass.ready, 40), "Whisper startup"
        for case, prompt in CASES:
            assert until(lambda: c.last_robot_speech_time is None or c.robot.getTime() -
                         c.last_robot_speech_time > c.robot_speech_suppression_duration_s + 1, 36)
            if case in ("stop", "interrupt"):
                c.say(EXPLANATION)
                assert until(lambda: bool(c.last_speaker_playback_state), 4)
            baseline, before = len(results), len(interruptions)
            start = time.monotonic()
            sd.play(np.frombuffer(clips[prompt], dtype="int16"), 16000)
            deadline = start + len(clips[prompt]) / 32000 + 7
            forwarded = False
            while time.monotonic() < deadline:
                tick(c, step)
                try:
                    heard = received.get_nowait()
                except Empty:
                    continue
                if matches(case, heard) and heard.last_voiced_at >= start:
                    c.transcripts.put(heard)
                    forwarded = True
                    break
            played = forwarded and until(lambda: len(results) > baseline, 30)
            valid = played and (
                "gravity" in c.last_utterance.lower() if case == "question" else
                c.last_utterance == "Stopped." if case == "stop" else
                "16 chairs" in c.last_utterance and (case != "interrupt" or len(interruptions) > before)
            )
            row = dict(case=case, matched=forwarded, passed=bool(valid),
                       timing=results[-1] if played else None)
            print("QA acoustic", row, flush=True)
            rows.append(row)
            if not played:
                c.cancel_pending_dialogue()
            assert not c.room.drive.key and not c.room.queue
    finally:
        sd.stop()
        listener.stop()
        c.log = log
        (folder / "acoustic.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    assert len(rows) == len(CASES) and all(r["passed"] for r in rows), "Acoustic check incomplete"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker-mic", required=True, action="store_true",
                        help="Play synthetic prompts and open the local microphone temporarily.")
    args = parser.parse_args()
    from tools.classroom_checks import main
    main("acoustic", speaker_mic=args.speaker_mic)
