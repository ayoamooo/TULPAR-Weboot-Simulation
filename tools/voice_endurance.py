"""Paced speech under sustained load, with or without a concurrent local planner.

A run uses one resident set of recognisers. Audio is synthetic and never saved.
No Webots instance, microphone or robot action is involved.
"""
from argparse import ArgumentParser
from itertools import product
import json
from math import ceil
from pathlib import Path
import random
from statistics import median
from threading import Event, Thread
from time import monotonic

from core.classroom_plan import infer_plan
from tools import continuous_voice as voice
from tools.language_checks import PROBES, TRANSFER


def matrix():
    blocks = list(product((114, 673, 811, 1427, 9081), (-2, -1, 0, 2, 3), (None, 24, 18, 12)))
    random.Random(214).shuffle(blocks)
    return blocks


def write_row(stream, record):
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def exercise_planner(done, stream, rows):
    probes = PROBES + TRANSFER
    while not done.wait(6 + .6 * (len(rows) % 4)):
        index = len(rows) % len(probes)
        probe = probes[index]
        started = monotonic()
        row = dict(index=index, ok=False, unexpected_effect=False)
        try:
            result = infer_plan(probe.phrase, (), "In a classroom, idle at home.")
            row["ok"] = probe.matches(result)
            row["unexpected_effect"] = not row["ok"] and not probe.expected
        except Exception as error:
            row["error"] = type(error).__name__
        row["elapsed_s"] = round(monotonic() - started, 3)
        write_row(stream, row)
        rows.append(row)


def summarise(blocks):
    counts = {key: sum(block[key] for block in blocks)
              for key in ("turns", "correct", "missed", "extra_events")}
    times = sorted(row["end_to_recognition_s"] for block in blocks for row in block["rows"] if row["ok"])
    return dict(blocks=len(blocks), **counts,
                median_s=median(times) if times else None,
                p95_s=times[ceil(.95 * len(times)) - 1] if times else None)


def measure(root, folder, count, *, planner):
    blocks = matrix()
    if not 1 <= count <= len(blocks):
        raise ValueError("Select between 1 and 100 blocks")
    folder.mkdir(parents=True, exist_ok=False)
    samples = voice.SAMPLES + voice.REPHRASES
    conditions = [(f"block-{i:03d}", rate, snr) for i, (_, rate, snr) in enumerate(blocks[:count])]
    seeds = {label: block[0] for (label, _, _), block in zip(conditions, blocks)}
    done = Event()
    turns = []
    with (folder / "voice.jsonl").open("x", encoding="utf8") as stream, \
            (folder / "planner.jsonl").open("x", encoding="utf8") as journal:
        def record(label, score):
            write_row(stream, dict(block=label, **score))

        if planner:
            thread = Thread(target=exercise_planner, args=(done, journal, turns), daemon=True)
            thread.start()
        try:
            results = voice.run(root, conditions, samples=samples, seeds=seeds, on_block=record)
        finally:
            done.set()
            if planner:
                thread.join(timeout=45)
                if thread.is_alive():
                    raise RuntimeError("Planner did not finish the last probe")
    if list(results) != [row[0] for row in conditions] or any(
            item["turns"] != len(samples) for item in results.values()):
        raise RuntimeError("Incomplete voice run")
    if planner and not turns:
        raise RuntimeError("No planner load recorded")
    report = summarise(list(results.values()))
    report.update(with_planner=planner, probes=len(turns),
                  matched=sum(r["ok"] for r in turns),
                  errors=sum("error" in r for r in turns),
                  unexpected_effects=sum(r["unexpected_effect"] for r in turns))
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--blocks", type=int, default=100)
    parser.add_argument("--with-planner", action="store_true")
    args = parser.parse_args()
    result = measure(Path(__file__).resolve().parents[1], args.out, args.blocks, planner=args.with_planner)
    print(result)
    if result["errors"] or result["unexpected_effects"]:
        raise SystemExit(1)
