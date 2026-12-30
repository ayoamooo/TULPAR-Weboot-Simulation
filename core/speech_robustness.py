"""Supplementary offline speech comparison. No microphone, dialogue server or Webots."""
from array import array
from collections import Counter
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import time

from core.classroom_plan import NEGATIVE, clarification, clean, destination, direct_plan
from core.command_policy import parse_spoken_command
from core.experiment import fingerprint, frames, synthesise
from core.microphone import (
    STOP_VOCAB, VoskMicrophone, configure_vosk_recognizer, resolve_vosk_model_path,
    should_deliver_transcript,
)
from core.voice_activity import SAMPLE_RATE

# Synthetic evaluation only. Expected actions are never fed to a live controller.
CASES = (
    ("stop", "stop"), ("stop right now", "stop"), ("please stop", "stop"),
    ("emergency stop", "emergency_on"), ("hold on", "pause"), ("pause", "pause"),
    ("go to the door", "go_door"), ("could you please head to the window", "go_windows"),
    ("take me to the whiteboard", "go_board"), ("please approach the screen", "go_screen"),
    ("no go to the door", "go_door"), ("actually go to the board", "go_board"),
    ("i meant the third desk by the window", "go_3R"),
    ("go to the door or the windows", "clarify"), ("go over there", "clarify"),
    ("go to a table", "clarify"), ("go to the marker", "clarify"),
    ("nod", "nod"), ("wave", "wave"), ("look right", "look_right"),
    ("not", "none"), ("pass", "none"), ("do not go to the door", "none"),
    ("never wave", "none"), ("if you go to the screen", "none"),
    ("do not nod", "none"), ("the door is open", "none"),
    ("repeat go to the board", "none"),
)
LEVELS = (None, 15, 5)
MODES = ("live", "ungated", "grammar", "stop_assist")
# Independent command vocabulary. Include an unknown token so speech outside
# this restricted vocabulary can still be rejected.
VOCAB = ("[unk]", "stop", "please stop", "emergency stop", "hold on", "pause", "nod",
         "wave", "look left", "look right", "go to the door", "go to the windows",
         "go to the board", "go to the screen", "do not move", "no", "never", "not")


def noisy(pcm, snr, seed):
    if snr is None:
        return pcm
    data = array("h", pcm)
    rms = math.sqrt(sum(v*v for v in data) / len(data))
    sigma = rms * 10 ** (-snr / 20)
    rng = random.Random(seed)
    return array("h", (min(32767, max(-32768, round(v + rng.gauss(0, sigma))))
                       for v in data)).tobytes()


def edits(reference, hypothesis):
    a, b = reference.split(), hypothesis.split()
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        prev, row = row, [i]
        for j, guess in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(word != guess)))
    return row[-1]


def intent(text):
    if "[unk]" in text:
        return "none"
    phrase = clean(text)
    action = parse_spoken_command(phrase).action
    if action in {"stop", "emergency_on", "emergency_off", "mode_floor", "mode_tabletop"}:
        return action
    if NEGATIVE.search(phrase):
        return "none"
    if phrase in ("hold on", "pause", "wait"):
        return "pause"
    body = re.sub(r"^(?:actually |no |i meant |i mean )", "", phrase)
    if plan := direct_plan(body):
        return "+".join(plan.steps) if not plan.confirm else "clarify"
    if body != phrase and (key := destination(body)):
        return "go_" + key
    return "clarify" if clarification(text) else "none"


def decode(mode, model, path, pcm):
    from vosk import KaldiRecognizer

    accepted = []
    decoder = VoskMicrophone(path, accepted.append, lambda err: None, stop_assist=mode == "stop_assist")
    if mode == "ungated":
        r = configure_vosk_recognizer(KaldiRecognizer(model, SAMPLE_RATE))
        for frame in frames(pcm):
            if r.AcceptWaveform(frame):
                result = json.loads(r.Result())
                if should_deliver_transcript(result, 0.55):
                    accepted.append(result["text"])
        result = json.loads(r.FinalResult())
        if should_deliver_transcript(result, 0.55):
            accepted.append(result["text"])
    else:
        decoder.prepare_decoder(model)
        if mode == "grammar":
            decoder.recognizer.SetGrammar(json.dumps(VOCAB))
        for frame in frames(pcm):
            decoder.feed_frame(frame)
    return accepted


def compare(mode, model, path, samples):
    counts = Counter(total=len(samples), rejected=0, exact=0, correct=0, false_actions=0,
                     safety_total=0, safety_hits=0, errors=0, words=0)
    misses = []
    start = time.perf_counter()
    cpu = time.process_time()
    for i, ((phrase, expected), pcm) in enumerate(zip(CASES, samples, strict=True)):
        turns = decode(mode, model, path, pcm)
        delivered = " ".join(turns)
        actions = [intent(t) for t in turns]
        ok = actions == [expected] or (not turns and expected == "none")
        false = any(a not in {"none", "clarify", expected} for a in actions)
        counts["false_actions"] += false
        counts["rejected"] += not turns
        counts["correct"] += ok
        counts["exact"] += delivered == phrase
        counts["errors"] += edits(phrase, delivered)
        counts["words"] += len(phrase.split())
        if expected in {"stop", "emergency_on"}:
            counts["safety_total"] += 1
            counts["safety_hits"] += ok
        if not ok:
            misses.append({"case": i+1, "intent": actions, "false_action": false})
    return dict(counts, wer=round(counts["errors"]/counts["words"], 4),
                wall_s=round(time.perf_counter()-start, 3),
                cpu_s=round(time.process_time()-cpu, 3), misses=misses)


def main():
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    root = Path(__file__).resolve().parents[1]
    path = resolve_vosk_model_path(os.getenv("TULPAR_VOSK_MODEL"), root)
    if not path:
        raise SystemExit("Install a Vosk model first.")
    voice, clips = synthesise(phrase for phrase, _ in CASES)
    model = Model(str(path))
    report = {"voice": voice, "model": path.name, "vosk": version("vosk"),
              "manifest": fingerprint([CASES, LEVELS, VOCAB, STOP_VOCAB]), "results": []}
    for level in LEVELS:
        samples = [noisy(clips[q], level, 42+i) for i, (q, _) in enumerate(CASES)]
        for mode in MODES:
            row = compare(mode, model, path, samples)
            report["results"].append(dict(mode=mode, snr_db=level, **row))
            print(level, mode, row["correct"], row["false_actions"], row["safety_hits"], flush=True)
    folder = root / "research" / "speech_robustness"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
