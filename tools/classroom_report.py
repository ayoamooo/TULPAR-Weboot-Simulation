"""Export a self-contained review of a full synthetic Aktobe campaign."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from .classroom_checks import CONDITIONS, SUITES, campaign_summary
else:
    from classroom_checks import CONDITIONS, SUITES, campaign_summary


TURNS = ("gravity", "count", "count_overlap", "stop_overlap", "outward_change", "return_change")
RETURNS = {
    "relative": ("relative",), "tour": ("flexible", "amended"),
    "trip_voice": ("reassigned",), "trip": ("reassigned",), "trip_reverse": ("reassigned",),
    "lesson": ("lesson",), "lesson_reverse": ("lesson",),
    "roundtrip": ("shelf",), "memory": ("shelf", "screen"), "board": ("board",), "desk": ("desk",),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def number(row, key):
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Missing or invalid measurement: {key}")
    return value


def latency_rows(data):
    if tuple(r["case"] for r in data) != TURNS:
        raise ValueError("Expected six distinct paced turns in capture order")
    result = []
    for r in data:
        if r["anchor"] not in ("recognition", "last_vad_voice"):
            raise ValueError("Unexpected response clock")
        item = {"case": r["case"], "anchor": r["anchor"]}
        for key in ("voice_to_playback_s", "recognition_s", "turn_to_dispatch_s", "speaker_s"):
            item[key] = number(r, key)
        total = sum(item[k] for k in ("recognition_s", "turn_to_dispatch_s", "speaker_s"))
        if (abs(total - item["voice_to_playback_s"]) > .0021
                or (r["anchor"] == "recognition" and item["recognition_s"] != 0)):
            raise ValueError("The recognition, dispatch and playback intervals disagree")
        if r["case"] == "count_overlap":
            item["input_to_hush_s"] = number(r, "input_to_hush_s")
            if "cue_to_hush_s" in r:
                item["cue_to_hush_s"] = number(r, "cue_to_hush_s")
        if r["case"] in ("outward_change", "return_change"):
            for key in ("speed_at_brake_rad_s", "recognition_to_brake_s",
                        "recognition_to_still_s", "brake_to_still_sim_s"):
                item[key] = number(r, key)
            if item["recognition_to_brake_s"] > item["recognition_to_still_s"]:
                raise ValueError("Wheel confirmation precedes the brake command")
            if r["anchor"] == "last_vad_voice":
                for event in ("brake_s", "still_s"):
                    interval = item["voice_to_" + event] = number(r, "voice_to_" + event)
                    if abs(interval - item["recognition_s"] - item["recognition_to_" + event]) > .001:
                        raise ValueError("Route change has inconsistent clock origins")
        result.append(item)
    return result


def panel_rows(data):
    if len(data) != len(CONDITIONS):
        raise ValueError("Expected three pairs of panel trials")
    result = []
    for i, (r, enabled) in enumerate(zip(data, CONDITIONS)):
        if r["panel"] is not enabled or r["pair"] != i // 2 + 1:
            raise ValueError("Panel conditions are out of order")
        event, = r["events"]
        if event["kind"] != "greeting" or event["reason"] != "completed":
            raise ValueError("Incomplete panel greeting")
        item = dict(panel=enabled, pair=r["pair"], wall_s=number(r, "wall_s"), cpu_ms=number(r, "cpu_ms"),
                    samples=number(r, "unique_samples"))
        if enabled != (item["samples"] > 0):
            raise ValueError("Panel samples disagree with the assigned condition")
        for channel in ("face", "arm", "gaze", "speech"):
            value = event["channels"][channel]
            item[channel] = number(value, "wall_latency_s") if value["onset"] else None
        item["spread_s"] = (number(event, "wall_onset_spread_s")
                            if None not in item.values() and not event["missing_channels"] else None)
        result.append(item)
    return result


def return_rows(suite, data):
    if tuple(r["visit"] for r in data) != RETURNS[suite]:
        raise ValueError(f"Unexpected return measurements for {suite}")
    result = []
    for r in data:
        limit = .08 if r["visit"] in {"lesson", "reassigned"} else .06
        item = dict(suite=suite, visit=r["visit"], error_m=number(r, "error_m"), limit_m=limit)
        if r["limit_m"] != limit or item["error_m"] >= limit:
            raise ValueError(f"Position error contradicts the reported pass for {suite}")
        if suite in {"roundtrip", "memory", "board", "desk"}:
            item["error_rad"] = number(r, "error_rad")
            if r["limit_rad"] != .1 or item["error_rad"] >= .1:
                raise ValueError(f"Heading error contradicts the reported pass for {suite}")
        result.append(item)
    return result


def review(folder):
    plan = read(folder / "plan.json")
    if (tuple(plan["suites"]) != SUITES or plan["microphone"] is not False
            or plan["sequential"] is not True):
        raise ValueError("Expected the entire synthetic classroom plan")
    summary = campaign_summary(folder, SUITES)
    if summary != read(folder / "summary.json") or summary["issues"]:
        raise ValueError("Campaign summary or configuration mismatch")
    config = summary["configuration"] or {}
    data = dict(revision=config.get("revision"), clean=config.get("sources_modified") is False,
                verified=summary["verified"], suites=summary["results"], latency=[], panel=[], returns=[])
    # A failed or unfinished suite stays visible but contributes no success measurements.
    for result in summary["results"]:
        if result["status"] != "passed":
            continue
        name = result["suite"]
        if name == "latency":
            data["latency"] = latency_rows(read(folder / name / "latency.json"))
        if name == "panel":
            data["panel"] = panel_rows(read(folder / name / "panel.json"))
        if name in RETURNS:
            data["returns"].extend(return_rows(name, read(folder / name / "returns.json")))
    return data


def write_report(folder, output):
    data = review(folder)
    raw = json.dumps(data, indent=2, allow_nan=False)
    tables = Path(__file__).with_name("report_tables.css").read_text(encoding="utf8")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8").replace("/*TABLES*/", tables)
    output.mkdir(parents=True, exist_ok=True)
    (output / "TULPAR-classroom.json").write_text(raw, encoding="utf8")
    (output / "TULPAR-classroom.html").write_text(
        template.replace("/*DATA*/", raw.replace("<", "\\u003c")), encoding="utf8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = write_report(args.folder, args.output)
    print(f"Classroom evidence in {args.output}. Verified: {report['verified']}")
