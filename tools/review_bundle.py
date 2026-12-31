"""Build an offline review of a single clean TULPAR runtime.

Run as python -B -m tools.review_bundle --help. No cameras or models are
opened here. Read only synthetic trial records and an allowlist of PNGs.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from shutil import copyfile
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from core.audio_features import RATE
from core.experiment import fingerprint
from research.audio_eval import probe_exports
from tools import classroom_report, d1_report, vision_replay
from tools.continuous_voice import CONDITIONS, NOISE_SEED, REPHRASES, SAMPLES, stimulus_hash


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def measure(value, key):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, key)
    return value


def lab_counts(rows):
    """Check reported thresholds again using the unrounded per-trial values."""
    counts = dict(tasks=0, responses=0, requests=0, onsets=0, signals=0, combined=0,
                  stops=0, brakes=0, total=len(rows), max_onset_ms=None)
    for row in rows:
        counts["tasks"] += row["passed"] is True
        response = row["response_s"]
        if response is not None:
            ok = measure(response, "response") <= row["limit_s"]
            require(row["within_response_target"] is ok, "Inconsistent response flag")
            counts["responses"] += ok
        if row["group"] == "stop":
            counts["stops"] += 1
            stop = row["stop_sim_s"]
            if stop is not None:
                ok = measure(stop, "stop") <= .20
                require(row["within_stop_target"] is ok, "Inconsistent stop flag")
                counts["brakes"] += ok
        expected = row["expected_channels"].split(", ")
        observed = [row[k + "_onset_s"] for k in expected if row[k + "_onset_s"] is not None]
        counts["signals"] += len(observed)
        if len(expected) < 2:
            continue
        counts["combined"] += 1
        requested = row["channel_spread_s"]
        if requested is not None:
            ok = measure(requested, "dispatch") <= .25
            require(row["within_coordination_target"] is ok, "Inconsistent dispatch flag")
            counts["requests"] += ok
        gap = row["sensor_spread_s"]
        if len(observed) == len(expected):
            spread = max(observed) - min(observed)
            require(gap is not None and math.isclose(spread, gap, abs_tol=1e-7),
                    "Observed signal times disagree")
            counts["onsets"] += spread <= .25
            counts["max_onset_ms"] = max(counts["max_onset_ms"] or 0, spread * 1000)
        else:
            require(gap is None, "An observed interval has missing signals")
    return counts


def stream_counts(blocks, samples):
    """A repeat request is delivered, but it cannot earn an intent match."""
    total = correct = missed = extras = 0
    by_case = []
    require(set(blocks) == {c[0] for c in CONDITIONS}, "Missing speech condition")
    for name, rate, snr in CONDITIONS:
        block = blocks[name]
        rows = block["rows"]
        require(block.get("microphone") is False and block.get("paced") is True
                and block["sapi_rate"] == rate and block["snr_db"] == snr
                and block["seed"] == NOISE_SEED + rate, "Unexpected speech conditions")
        require(block["turns"] == len(rows) == len(samples), "Incomplete speech stream")
        hits = drops = repeats = 0
        for sample, row in zip(samples, rows, strict=True):
            require((row["case"], row["expected"]) == (sample.name, sample.expected),
                    "Changed speech cases")
            events = row["events"]
            require(type(events) is int and events >= 0, "Invalid delivery count")
            ok = events == 1 and row["observed"] == sample.expected
            require(row["ok"] is ok, "Unverified speech match")
            hits += ok
            drops += events == 0
            repeats += max(0, events - 1)
            if not ok:
                by_case.append(dict(block=name, case=sample.name, observed=row["observed"]))
        require((hits, drops) == (block["correct"], block["missed"])
                and type(block["extra_events"]) is int and block["extra_events"] >= repeats,
                "Speech totals disagree")
        total += len(rows)
        correct += hits
        missed += drops
        extras += block["extra_events"]
    return dict(total=total, correct=correct, missed=missed, extra=extras, exceptions=by_case)


def speech_evidence(report, samples, revision):
    require(report.get("revision") == revision and report.get("stimulus_sha256") == stimulus_hash(samples),
            "Speech evidence must use the same revision and stimuli")
    return stream_counts(report["blocks"], samples)


def check_pilots(report):
    require(report.get("probe_in_head") is True and report["sample_rate"] == RATE
            and all(report[k] is False for k in ("microphone", "pcm_saved", "motor_control")),
            "The pilot must run from the committed offline probe")
    keys = probe_exports.KEYWORDS
    inputs = (*keys, *probe_exports.NEGATIVES, *probe_exports.SENTENCES)
    variants = probe_exports.CONDITIONS
    require(report["stimulus_sha256"] == fingerprint([inputs, variants])
            and report["model_files"] == dict(probe_exports.FROZEN.values()),
            "Unexpected inputs or model files")
    words, tones = report["word_trials"], report["vocal_probes"]
    expected = [(block, word or "silence", word if word in keys else "_unknown_" if word else "_silence_")
                for block, _, _ in variants for word in (*keys, *probe_exports.NEGATIVES, None)]
    require([(x["condition"], x["stimulus"], x["expected"]) for x in words] == expected,
            "Unexpected keyword controls")
    require([(x["condition"], x["sentence"]) for x in tones] ==
            [(block, i) for block, _, _ in variants for i in range(len(probe_exports.SENTENCES))],
            "Unexpected vocal probes")
    for key in ("pilot", "vosk"):
        require(probe_exports.score(words, key) == report["keyword_summary"][key],
                "Keyword metrics disagree")
        for block, _, _ in variants:
            subset = [r for r in words if r["condition"] == block]
            require(probe_exports.score(subset, key) == report["by_condition"][block][key],
                    "Keyword condition metrics disagree")
    require(probe_exports.stability(tones) == report["tone_summary"], "Vocal metrics disagree")
    return dict(keywords=report["keyword_summary"], tone=report["tone_summary"],
                revision=report["revision"])


VIEWS = ("hero", "front", "three-quarter", "side", "rear", "working-distance", "visor",
         "look-left", "wave", "held", "left-hand", "speech", "present-left", "present-right")


def sensor_samples(motion):
    """Retain desired and measured angles from the same simulation frame."""
    samples = []
    for row in motion["frames"]:
        at = measure(row["at"], "Invalid sensor timestamp")
        require(not samples or at > samples[-1][0], "Non-increasing sensor time")
        for key in ("joints", "command"):
            require(len(row[key]) == 6 and all(type(x) in (int, float) and math.isfinite(x)
                                               for x in row[key]), "Invalid joint vector")
        samples.append([at, *row["joints"], *row["command"]])
    times = {row[0] for row in samples}
    shots = motion["shots"]
    require(set(shots) == set(VIEWS) and all(t in times for t in shots.values())
            and len(set(shots.values())) == len(VIEWS), "Missing or mistimed robot views")
    return samples


def check_robot(folder, revision):
    from tools.robot_review import check_summary, joint_summary

    meta, outcome = read(folder / "manifest.json"), read(folder / "outcome.json")
    require(__debug__ and meta["suite"] == "robot" and meta["revision"] == revision
            and meta["sources_modified"] is False and meta["microphone"] is False
            and outcome["passed"] is True and outcome["exit_code"] == 0
            and not outcome.get("webots_errors"), "Missing clean robot review")
    motion = read(folder / "motion.json")
    samples = sensor_samples(motion)
    actual = joint_summary(motion["frames"])
    check_summary(actual)
    require(actual == motion["summary"], "Motion summary mismatch")
    return dict(metrics=actual, frame_count=len(samples), views=VIEWS, shots=motion["shots"],
                samples=samples)


def live_readings(folder):
    """Keep the original Webots response separate from any later OCR replay."""
    titles = {}
    visits = []
    for suite in ("slide", "alternate"):
        lines = (folder / suite / "checks.log").read_text(encoding="utf8").splitlines()
        heading, = [s.removeprefix("QA heading ") for s in lines if s.startswith("QA heading ")]
        text, separator, _ = heading.partition(" The slide title reads ")
        titles[(suite, "frame")] = text if separator else None
    for suite in ("roundtrip", "memory", "board", "desk"):
        lines = (folder / suite / "checks.log").read_text(encoding="utf8").splitlines()
        times = [float(s.split()[-1]) for s in lines if s.startswith("QA camera response (wall s) ")]
        reports = [s for s in lines if s.startswith("QA report ")]
        for label, elapsed, text in zip(classroom_report.RETURNS[suite], times, reports, strict=True):
            match = re.search(r'“([^”]+)”', text)
            titles[(suite, label)] = match[1] if match else None
            visits.append(dict(suite=suite, view=label, elapsed_s=measure(elapsed, "camera time"),
                               label=titles[(suite, label)]))
    return titles, visits


def interaction_examples(folder):
    """Select only instrumented, synthetic exchanges from verified test suites."""
    def lines(suite):
        log = folder / suite
        meta = read(log / "manifest.json")
        require(meta["microphone"] is False and meta["suite"] == suite, "Expected synthetic inputs")
        return (log / "checks.log").read_text(encoding="utf8").splitlines()

    routes = []
    for suite, marker in (("spatial", "grounded"), ("relative", "relative proposal"),
                          ("tour", "mid-trip edit"), ("tour", "inserted while blocked"),
                          ("trip_voice", "trip proposal")):
        records = lines(suite)
        idx, = [i for i, line in enumerate(records) if line.startswith("QA " + marker + " ")]
        inputs = [s.removeprefix("QA synthetic input ") for s in records[:idx]
                  if s.startswith("QA synthetic input ")]
        _, separator, proposed = records[idx].partition(") ")
        require(inputs and inputs[-1].strip() and separator and proposed.strip(), "Missing route exchange")
        clarification = next((s.removeprefix("QA first pass unresolved ") for s in records[:idx]
                              if s.startswith("QA first pass unresolved ")), "")
        routes.append(dict(suite=suite, marker=marker, request=inputs[-1], response=proposed,
                           clarification=clarification))
        if suite == "trip_voice":
            for key in ("title", "explanation"):
                prefix = "QA trip " + key + " "
                value, = [s.removeprefix(prefix) for s in records[idx+1:] if s.startswith(prefix)]
                require(value.strip(), "Missing inspection response")
                routes[-1][key] = value

    records = lines("conversation")
    dialogue = []
    for line in records:
        match = re.fullmatch(r"QA topic (.+?\?) (\d+(?:\.\d+)?) (.+)", line)
        if match:
            dialogue.append(dict(question=match[1], dispatch_s=measure(float(match[2]), "Dispatch"),
                                 answer=match[3]))
    require(len(dialogue) == 6 and len({r["question"] for r in dialogue}) == 6,
            "Expected six separate dialogue turns")
    middle = median(row["dispatch_s"] for row in dialogue)
    recorded, = [float(s.split()[-1]) for s in records if s.startswith("QA topic median to dispatch ")]
    require(abs(middle - recorded) <= .00101, "Inconsistent dialogue measurements")
    return dict(routes=routes, dialogue=dialogue, median_s=recorded)


def check_reader(folder, replay, revision):
    import cv2 as cv

    require(replay["revision"] == revision and replay["microphone"] is False
            and replay["native_child_exited"] is True and replay["next_read_ok"] is True
            and measure(replay["native_cancel_s"], "Invalid cancellation interval") < 1
            and replay["blank_rejected"] is True
            and replay["unreadable_rejected"] is True
            and replay["independent_card"].casefold() == "tidal energy",
            "Incomplete reader controls")
    verified = []
    titles, live = live_readings(folder)
    for row, case in zip(replay["camera_readings"], vision_replay.CASES, strict=True):
        suite, label, expected = case
        require((row["suite"], row["view"], row["expected"]) == case,
                "Unexpected camera stimulus")
        png = folder / suite / ("synthetic-" + label + ".png")
        image = cv.imread(str(png)) if png.is_file() else None
        require(image is not None, "Missing camera frame")
        pixels = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
        require(sha256(pixels.tobytes()).hexdigest() == row["bgra_sha256"],
                "Saved camera frame differs from the replay")
        ok = row["actual"].casefold() == expected.casefold()
        require(ok is row["match"], "Camera comparison flag disagrees")
        measure(row["wall_s"], "Invalid OCR duration")
        original = titles[(suite, label)]
        verified.append(dict(row, file=f"camera/{suite}-{label}.png", live_text=original,
                             live_match=(original or "").casefold() == expected.casefold()))
    require(replay["passed"] is all(row["match"] for row in verified), "Inconsistent replay result")
    return dict(frames=verified, live=live, cancel_s=replay["native_cancel_s"],
                independent=replay["independent_card"])


def package(folder):
    """Generate a portable inventory and cross-check the ZIP against its source."""
    hashes = {p.relative_to(folder).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in sorted(folder.rglob("*")) if p.is_file()}
    inventory = "SHA256SUMS.txt"
    require(inventory not in hashes, "Inventory already exists")
    listing = "".join(f"{digest}  {name}\n" for name, digest in hashes.items())
    (folder / inventory).write_text(listing, encoding="utf8", newline="\n")
    path = folder.parent / (folder.name + ".zip")
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name in [*hashes, inventory]:
            archive.write(folder / name, name)
    with ZipFile(path) as archive:
        require(archive.testzip() is None and archive.read(inventory).decode() == listing
                and len(archive.namelist()) == len(hashes)+1
                and all(sha256(archive.read(k)).hexdigest() == v for k, v in hashes.items()),
                "Archive differs from report")
    return path


def build(*, classroom, lab, robot, reader, pilot, stream, rephrases, output):
    """Export public-facing measurements without paths or unfiltered event logs."""
    require(not output.exists() and not (output.parent / (output.name + ".zip")).exists(),
            "Choose an unused output directory")
    data = classroom_report.review(classroom)
    manifest, rows = d1_report.audit(lab)
    revision = manifest["revision"]
    require(re.fullmatch("[0-9a-f]{40}", revision) and data["revision"] == revision
            and manifest["input"] == "synthetic_sapi_vad_vosk"
            and manifest["working_tree_modified"] is False and data["clean"] is True
            and data["verified"] is True, "Expected the same clean, complete build")
    require(len(rows) == 144 and len(data["suites"]) == 19, "Incomplete experiment")
    lab_metrics = lab_counts(rows)
    camera = check_reader(classroom, read(reader), revision)
    model = check_pilots(read(pilot))
    require(model["revision"] == revision, "The audio probes must use the same build")
    summary = dict(revision=revision, lab=lab_metrics, experiment=manifest["experiment_id"],
                   classroom=data, robot=check_robot(robot, revision), camera=camera,
                   examples=interaction_examples(classroom),
                   pilot=model, stream=speech_evidence(read(stream), SAMPLES, revision),
                   rephrases=speech_evidence(read(rephrases), REPHRASES, revision))
    encoded = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    require(template.count("/*REPORT*/") == 1, "Unexpected report template")
    output.mkdir(parents=True)
    for name in ("camera", "robot", "records"):
        (output / name).mkdir()
    for name in VIEWS + ("sensor",):
        copyfile(robot / "renders" / f"{name}.png", output / "robot" / f"{name}.png")
    copyfile(robot / "motion.json", output / "records/motion.json")
    for row in camera["frames"]:
        source = classroom / row["suite"] / ("synthetic-" + row["view"] + ".png")
        copyfile(source, output / row["file"])
    for source, name in ((reader, "camera"), (pilot, "pilot"), (stream, "speech"),
                         (rephrases, "rephrases")):
        copyfile(source, output / "records" / (name + ".json"))
    classroom_report.write_report(classroom, output / "records")
    d1_report.write_report(lab, output / "records", "realtime")
    (output / "records/results.json").write_text(encoded + "\n", encoding="utf8")
    (output / "index.html").write_text(template.replace("/*REPORT*/", encoded.replace("<", "\\u003c")),
                                       encoding="utf8")
    return package(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("classroom", "lab", "robot", "reader", "pilot", "stream", "rephrases", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(build(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
