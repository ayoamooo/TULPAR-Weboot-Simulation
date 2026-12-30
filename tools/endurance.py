"""One-hour real-time classroom reliability check. Uses synthetic speech only."""
import json
import math
import time


def exercise(c, step, path, model, folder, tick):
    import psutil
    from core.dialogue import warm_local_dialogue
    from core.speech_robustness import decode, synthesise

    phrases = ("Wave", "How many chairs are there?", "What is gravity?", "Stop")
    _, clips = synthesise(phrases)
    inputs = [decode("stop_assist", model, path, clips[q]) for q in phrases]
    if not all(len(x) == 1 for x in inputs):
        raise RuntimeError("A synthetic probe did not produce exactly one transcript")
    assert warm_local_dialogue()
    for _ in range(30):
        tick(c, step)
    process = psutil.Process()
    output = folder / "endurance.json"
    rows = []
    origin = time.monotonic()
    initial = c.robot.getTime()
    start = tuple(c.gps.getValues()[:2])
    latest = None
    ticks = 0
    while True:
        tick(c, step)
        ticks += 1
        elapsed = time.monotonic() - origin
        if elapsed >= 60 * len(rows) and len(rows) < 60:
            i = len(rows) % len(inputs)
            latest = c.last_robot_speech_wall
            c.transcripts.put(inputs[i][0])
            rows.append(dict(minute=len(rows), probe=i, ticks=ticks,
                             rss_mb=round(process.memory_info().rss / 1048576, 1),
                             threads=process.num_threads(), sent=round(elapsed, 3)))
        if rows and "valid" not in rows[-1]:
            age = elapsed - rows[-1]["sent"]
            if latest != c.last_robot_speech_wall or age > 45:
                reply = (c.last_utterance or "").lower()
                valid = (c.action == "wave", "16 chairs" in reply,
                         "gravity" in reply or "mass" in reply, "stopped" in reply)
                rows[-1].update(valid=bool(valid[i] and latest != c.last_robot_speech_wall),
                                dispatch_s=round(age, 3))
                output.write_text(json.dumps(rows, indent=2), encoding="utf8")
        offset = math.dist(start, c.gps.getValues()[:2])
        if c.room.drive.key or not math.isfinite(offset) or offset > .08:
            raise RuntimeError("Unexpected travel during the stationary probes")
        if elapsed >= 3600:
            break
    summary = dict(duration_s=round(elapsed, 2), simulation_s=c.robot.getTime()-initial,
                   ticks=ticks, passed=sum(r.get("valid", False) for r in rows), total=len(rows),
                   peak_rss_mb=max(r["rss_mb"] for r in rows), microphone=False)
    (folder / "endurance-summary.json").write_text(json.dumps(summary), encoding="utf8")
    print("QA endurance", summary, flush=True)
    assert summary["passed"] == 60
