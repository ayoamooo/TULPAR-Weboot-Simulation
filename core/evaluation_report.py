"""Rebuild D1 summaries from a single experiment, counting absent results."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys

from core.experiment import fingerprint


def durations(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values)}


def summarise(runs, results):
    groups = defaultdict(list)
    for run in runs:
        group = run["kind"] if run["kind"] != "dialogue" else "dialogue_" + run["condition"]
        groups[group].append(results.get(run["run_id"], {"observed": "missing_result"}))
    summary = {}
    for group, rows in groups.items():
        passed = sum(bool(row.get("passed")) for row in rows)
        thresholds = {}
        for key in ("within_response_target", "within_coordination_target", "within_stop_target"):
            valid = [row[key] for row in rows if row.get(key) is not None]
            thresholds[key] = {"valid": len(valid), "met": sum(valid)}
        summary[group] = {
            "planned": len(rows), "passed": passed, "success_rate": passed / len(rows),
            "outcomes": dict(Counter(row["observed"] for row in rows)),
            "missing_channels": dict(Counter(name for row in rows
                                             for name in row.get("missing_channels", []))),
            "targets": thresholds,
            "timings": {key: durations(rows, key) for key in (
                "response_s", "playback_response_s", "channel_spread_s",
                "dialogue_generation_s", "stop_sim_s", "approach_sim_s",
            )},
        }
    return summary


def from_folder(folder):
    config = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    runs = config["runs"]
    if fingerprint(runs) != config["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch.")
    ids = {run["run_id"] for run in runs}
    results = {}
    with (folder / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["experiment_id"] != config["experiment_id"]:
                raise ValueError("Mixed experiment IDs.")
            if event["command"] == "evaluation" and event["outcome"] == "result":
                run_id = event["run_id"]
                if run_id not in ids or run_id in results:
                    raise ValueError("Unplanned or duplicate result.")
                results[run_id] = event
    return summarise(runs, results)


if __name__ == "__main__":
    print(json.dumps(from_folder(Path(sys.argv[1])), indent=2))
