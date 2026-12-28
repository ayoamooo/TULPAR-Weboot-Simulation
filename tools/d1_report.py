"""Verify a full D1 archive and build a portable report without touching the experiment."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.evaluation import measure
from core.evaluation_report import summarise
from core.experiment import build_manifest, fingerprint


CHANNELS = {"voice_output": "speech", "face_display": "face", "arm_pose": "arm"}
LIMITS = {"direct": 2, "warm": 5, "cold": 60}


def onset_times(run, events):
    """Match the first actual spoken response, excluding setup, thinking and arrival."""
    channels = [CHANNELS[name] for name in run["channels"]]
    times = dict.fromkeys(channels)
    requested = dict.fromkeys(channels)
    end = next((e["monotonic_s"] for e in events
                if e["command"] == "stimulus" and e["outcome"] == "ended"), None)
    signals = [e for e in events if e["command"] == "interaction_channel"]
    response = next((e for e in signals if e["channel"] == "speech"
                     and e["outcome"] == "dispatched"), None)
    if response is not None and end is not None:
        for event in signals:
            channel = event["channel"]
            if event["interaction_id"] != response["interaction_id"] or channel not in times:
                continue
            if event["outcome"] == "dispatched" and requested[channel] is None:
                requested[channel] = event["monotonic_s"] - end
            elif event["outcome"] == "onset" and requested[channel] is not None and times[channel] is None:
                times[channel] = event["wall_time"] - end
    missing = [name for name, time in times.items() if time is None]
    spread = max(times.values()) - min(times.values()) if len(times) > 1 and not missing else None
    return {
        **{name + "_request_s": requested.get(name) for name in CHANNELS.values()},
        "speech_onset_s": times.get("speech"), "face_onset_s": times.get("face"),
        "arm_onset_s": times.get("arm"), "sensor_spread_s": spread,
        "missing_onsets": ", ".join(missing), "expected_channels": ", ".join(channels),
    }


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    runs = manifest["runs"]
    if (manifest["profile"] != "full" or fingerprint(runs) != manifest["manifest_sha256"]
            or fingerprint(runs) != fingerprint(build_manifest())):
        raise ValueError("Expected the unchanged full D1 catalogue.")
    planned = {r["run_id"]: r for r in runs}
    results, timings, active = {}, {}, {}
    with (folder / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["experiment_id"] != manifest["experiment_id"]:
                raise ValueError("Mixed experiment IDs.")
            key = event.get("run_id")
            if key is None:
                continue
            if key not in planned:
                raise ValueError("Unplanned trial ID.")
            kind = event["command"], event["outcome"]
            if kind == ("stimulus", "started"):
                if key in active or key in results:
                    raise ValueError(f"Repeated stimulus for {key}")
                active[key] = []
            if kind != ("evaluation", "result"):
                if key in active:
                    active[key].append(event)
                continue
            if key in results:
                raise ValueError(f"Duplicate result for {key}")
            # Setup failures can legitimately have no stimulus and no timings.
            events = active.pop(key, [])
            run = planned[key]
            rebuilt = measure(run, events, event["observed"])
            for field, value in rebuilt.items():
                if field not in event or value != event[field]:
                    raise ValueError(f"{key} disagrees with its event stream on {field}")
            results[key] = rebuilt
            timings[key] = onset_times(run, events)
    summary = summarise(runs, results)
    if summary != json.loads((folder / "summary.json").read_text(encoding="utf8")):
        raise ValueError("Stored summary differs from recomputed trial results.")
    rows = []
    for index, run in enumerate(runs, 1):
        key = run["run_id"]
        group = "dialogue_" + run["condition"] if run["kind"] == "dialogue" else run["kind"]
        result = results.get(key, {"observed": "missing_result", "passed": False})
        row = dict(index=index, run_id=key, group=group, prompt=run["prompt"], pose=run["pose"],
                   expected=run["expected"], limit_s=LIMITS[run["condition"]])
        for field in ("observed", "passed", "response_s", "playback_response_s", "dialogue_generation_s",
                      "channel_spread_s", "stop_sim_s", "approach_sim_s", "within_response_target",
                      "within_coordination_target", "within_stop_target"):
            row[field] = result.get(field)
        row["missing_dispatches"] = ", ".join(result.get("missing_channels", []))
        row.update(timings.get(key) or onset_times(run, []))
        rows.append(row)
    return manifest, rows


def write_report(folder, output, mode):
    manifest, rows = audit(folder)
    metadata = {k: manifest.get(k) for k in ("experiment_id", "revision", "voice", "dialogue_model",
                                            "working_tree_modified", "manifest_sha256", "world_sha256",
                                            "controller_sha256", "vosk_sha256", "seed")}
    metadata["mode"] = mode
    data = json.dumps({"meta": metadata, "rows": rows}, allow_nan=False).replace("<", "\\u003c")
    tables = Path(__file__).with_name("report_tables.css").read_text(encoding="utf8")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8").replace("/*TABLES*/", tables)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "TULPAR-D1.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "TULPAR-validation.html").write_text(template.replace("/*DATA*/", data), encoding="utf8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["realtime", "fast", "unspecified"], default="unspecified")
    args = parser.parse_args()
    trials = write_report(args.folder, args.output, args.mode)
    print(f"{sum(r['passed'] for r in trials)}/{len(trials)} functional passes. Report in {args.output}")
