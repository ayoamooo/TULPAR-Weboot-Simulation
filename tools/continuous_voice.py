"""Paced multi-turn synthetic speech test. Does not open a microphone or send actions.

Run python -B -m tools.continuous_voice --out outputs/voice/<unique-name>.json
on the Webots host. All input is generated in RAM. Report timing, token error,
decoder and intent agreement, never PCM, hypotheses or user conversations.
"""
from __future__ import annotations

from argparse import ArgumentParser
from array import array
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

from core.classroom_plan import clean, room_count_query
from core.command_policy import is_affirmative
from core.experiment import fingerprint, synthesise
from core.microphone import DEFAULT_MODEL_RELATIVE_PATH, VoskMicrophone
from core.speech_robustness import edits, intent
from core.voice_activity import FRAME_BYTES, SAMPLE_RATE


@dataclass(frozen=True)
class Sample:
    name: str
    text: str
    expected: str
    pause: float = 0.
    gap: float = 1.35


# The "|" indicates a clause boundary rendered as two independent pieces of
# speech. Speech and gaps share a single stationary noise floor in each block.
SAMPLES = (
    Sample("count", "How many chairs are in this room?", "count_chairs"),
    Sample("hesitation", "Could you tell me|how many student desks are in this classroom?", "count_desks", .32),
    Sample("short", "Wave", "wave", gap=1.05),
    Sample("short_yes", "Yes", "yes", gap=1.05),
    Sample("short_no", "No", "no", gap=1.05),
    Sample("replacement", "Actually go to the board", "go_board"),
    Sample("withdraw", "Do not go to the door", "negative"),
    Sample("address", "Hey robot, could you tell me how many chairs are in this room?", "count_chairs"),
    Sample("stop", "Stop", "stop"),
    Sample("after_stop", "How many desks are there?", "count_desks"),
)
CONDITIONS = (("clean", 0, None), ("steady", 2, 18), ("stress", -1, 12))
NOISE_SEED = 2901
REPHRASES = (
    Sample("full_gesture", "Please wave your hand", "wave"),
    Sample("decline", "No", "no"),
    Sample("withdraw_gesture", "Do not wave your hand", "negative"),
    Sample("pause", "Wait", "pause"),
    Sample("directed_gesture", "Wave with your left hand", "wave_left"),
    Sample("stop", "Stop", "stop"),
)


def classify(text):
    if not text:
        return "unclear"
    if room_count_query(text):
        return room_count_query(text)
    if is_affirmative(text):
        return "yes"
    if text == "no":
        return "no"
    if any(w in text.split() for w in ("not", "never", "don't")):
        return "negative"
    return intent(text)


def sequence(clips, snr, *, seed, samples=SAMPLES):
    """Mix after assembling the entire block, including all internal silences."""
    signal = array("h", [0]) * SAMPLE_RATE
    spans = []
    power = count = 0
    for case in samples:
        start = len(signal)
        for index, text in enumerate(case.text.split("|")):
            if index:
                signal.extend([0] * round(SAMPLE_RATE * case.pause))
            piece = array("h", clips[text])
            power += sum(v * v for v in piece)
            count += len(piece)
            signal.extend(piece)
        spans.append((case, start / SAMPLE_RATE, len(signal) / SAMPLE_RATE))
        signal.extend([0] * round(SAMPLE_RATE * case.gap))
    signal.extend([0] * SAMPLE_RATE)
    if snr is not None:
        sigma = math.sqrt(power / count) * 10 ** (-snr / 20)
        noise = random.Random(seed)
        signal = array("h", (min(32767, max(-32768, round(v + noise.gauss(0, sigma)))) for v in signal))
    return signal.tobytes(), spans


def evaluate(spans, events, started):
    """Associate by VAD time, never by the nearest matching word."""
    from core.free_speech import SpeechTurn
    rows = []
    extras = 0
    for case, begin, end in spans:
        matching = [e for e in events if begin <= e.last_voiced_at - started < end + case.gap]
        extras += max(0, len(matching) - 1)
        entry = matching[0] if matching else None
        obj = entry.transcript if entry else None
        text = obj.text if isinstance(obj, SpeechTurn) else obj
        text = clean(text) if isinstance(text, str) else ""
        actual = classify(text) if entry else "missed"
        ref = clean(case.text.replace("|", " "))
        rows.append(dict(case=case.name, expected=case.expected, observed=actual,
                         ok=actual == case.expected and len(matching) == 1,
                         events=len(matching), edits=edits(ref, text), words=len(ref.split()),
                         decoder=entry.decoder if entry else None,
                         end_to_recognition_s=round(entry.recognised_at - started - end, 3) if entry else None,
                         vad_to_recognition_s=round(entry.recognised_at - entry.last_voiced_at, 3) if entry else None))
    extras += len(events) - sum(row["events"] for row in rows)
    times = [r["end_to_recognition_s"] for r in rows if r["ok"]]
    return dict(turns=len(rows), correct=sum(r["ok"] for r in rows), extra_events=extras,
                missed=sum(not r["events"] for r in rows),
                word_error_rate=round(sum(r["edits"] for r in rows) / sum(r["words"] for r in rows), 4),
                median_correct_s=round(statistics.median(times), 3) if times else None,
                max_correct_s=max(times, default=None), rows=rows)


def run(root, conditions=CONDITIONS, *, samples=SAMPLES, seeds=None, on_block=None):
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    path = root / DEFAULT_MODEL_RELATIVE_PATH
    events, faults = [], []
    mic = VoskMicrophone(path, events.append, faults.append, stop_assist=True,
                         free_speech_root=root, time_responses=True, read_only_query=room_count_query)
    mic.prepare_decoder(Model(str(path)))
    if not mic.second_pass:
        raise RuntimeError("Local Whisper unavailable")
    mic.second_pass.start()
    results = {}
    try:
        deadline = time.monotonic() + 60
        while not mic.second_pass.ready:
            if faults or time.monotonic() > deadline:
                raise RuntimeError(f"Decoder startup failed: {faults}")
            time.sleep(.02)
        for label, rate, snr in conditions:
            voice, clips = synthesise([part for s in samples for part in s.text.split("|")], rate=rate)
            seed = NOISE_SEED + rate if seeds is None else seeds[label]
            pcm, spans = sequence(clips, snr, seed=seed, samples=samples)
            events.clear()
            started = time.monotonic()
            jitter = 0.
            for pos in range(0, len(pcm), FRAME_BYTES):
                target = started + (pos + FRAME_BYTES) / (2 * SAMPLE_RATE)
                time.sleep(max(0., target - time.monotonic()))
                jitter = max(jitter, time.monotonic() - target)
                mic.feed_frame(pcm[pos:pos + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"), target)
            if faults:
                raise RuntimeError(str(faults))
            summary = evaluate(spans, list(events), started)
            summary.update(voice=voice, sapi_rate=rate, snr_db=snr, max_injection_lag_s=round(jitter, 3),
                           second_pass=mic.second_pass.path.name, noise_filter=mic.noise is not None,
                           fast_path=mic.second_pass.short_path.name if mic.second_pass.short_path else None,
                           seed=seed, microphone=False, paced=True)
            results[label] = summary
            if on_block is not None:
                on_block(label, summary)
            print(label, {k: v for k, v in summary.items() if k != "rows"}, flush=True)
            for row in summary["rows"]:
                if not row["ok"]:
                    print("Mismatch", row, flush=True)
        return results
    finally:
        mic.stop()


def stimulus_hash(samples):
    """Bind scores to the exact text, timing, order and noise settings."""
    return fingerprint(dict(samples=[asdict(sample) for sample in samples],
                            conditions=CONDITIONS, seed=NOISE_SEED, rate=SAMPLE_RATE, frame=FRAME_BYTES))


def evidence_revision(root):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "core", "tools/continuous_voice.py"], cwd=root)
    if changes:
        raise RuntimeError("Record speech evidence from a clean decoder and test driver")
    return revision


def capture(root, samples, *, evidence=False):
    revision = evidence_revision(root) if evidence else None
    blocks = run(root, samples=samples)
    if not evidence:
        return blocks
    if evidence_revision(root) != revision:
        raise RuntimeError("The decoder revision changed during speech capture")
    return dict(revision=revision, stimulus_sha256=stimulus_hash(samples), blocks=blocks)


def main():
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", action="store_true",
                        help="Verify clean sources before and after the run and include the revision and stimulus hash")
    parser.add_argument("--rephrases", action="store_true",
                        help="Test explicit gestures, withdrawal and pause separately from the 30-turn run")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    root = Path(__file__).resolve().parents[1]
    data = capture(root, REPHRASES if args.rephrases else SAMPLES, evidence=args.evidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


if __name__ == "__main__":
    main()
