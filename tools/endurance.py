"""One-hour classroom checks using synthetic speech and scripted test instructions."""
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


def exercise_routes(c, step, path, model, folder, tick, *, smoke=False):
    """Replace an active tour, then interrupt its final gesture. No scene edits."""
    import psutil
    from core.dialogue import warm_local_dialogue
    from core.speech_robustness import decode, synthesise

    probes = ("What is gravity?", "Stop")
    _, clips = synthesise(probes)
    answers = [decode("stop_assist", model, path, clips[q]) for q in probes]
    assert all(len(x) == 1 for x in answers)
    assert warm_local_dialogue()
    process = psutil.Process()
    r = c.room
    cycles = 2 if smoke else 60
    rows = []
    for _ in range(160):
        tick(c, step)
    started = time.monotonic()
    initial = c.robot.getTime()

    def until(condition, label, timeout):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end, (label, r.drive.key, r.current, r.proposed, c.action)
            tick(c, step)

    def issue(text):
        c.dispatch_spoken_text(text, keyboard=True)
        tick(c, step)

    def stopped():
        return not (r.drive.key or r.current or r.queue or r.saved or r.proposed or c.action)

    def pose():
        xy = tuple(c.gps.getValues()[:2])
        assert all(map(math.isfinite, xy))
        return xy

    for cycle in range(cycles):
        key = "windows" if cycle % 2 == 0 else "door"
        start = time.monotonic()
        assert stopped()
        latest = c.last_robot_speech_wall
        c.transcripts.put(answers[0][0])
        until(lambda: c.last_robot_speech_wall != latest and c.dialogue_pending_epoch is None,
              "dialogue", 28)
        assert stopped() and any(s in c.last_utterance.lower() for s in ("gravity", "mass", "attract"))
        response = time.monotonic() - start
        origin = pose()
        issue("Visit the screen, then the bookshelf and come back.")
        assert r.proposed == ("go_screen", "go_shelf", "return_origin"), r.proposed
        issue("yes")
        until(lambda: r.drive.key == "screen" and math.dist(pose(), origin) >= .09, "set off", 9)
        if cycle % 2:
            issue("pause")
            assert r.saved and not r.drive.key
            issue("resume")
            assert r.drive.key == "screen"
        issue("Actually, go to the " + key + " and wave instead.")
        assert r.proposed == ("go_" + key, "wave") and not (r.current or r.queue or r.saved or r.drive.key)
        until(lambda: c.current_wheel_speed <= .08, "halt for change", 3)
        held = pose()
        for _ in range(14):
            tick(c, step)
        assert math.dist(held, pose()) < .03
        issue("yes")
        assert r.drive.key == key and r.queue == ["wave"]
        until(lambda: c.action == "wave", "redirected arrival", 52)
        assert r.last_place == key and not r.drive.key
        c.transcripts.put(answers[1][0])
        until(lambda: stopped() and c.pending_stop_time is None, "voice stop", 4)
        elapsed = time.monotonic() - start
        held = pose()
        rest = time.monotonic() + (2 if smoke else max(2, 60 - elapsed))
        drift = 0.
        while time.monotonic() < rest:
            tick(c, step)
            drift = max(drift, math.dist(held, pose()))
            assert stopped() and drift < .04, ("stale movement", cycle, drift)
        rows.append(dict(cycle=cycle, destination=key, pause_resume=bool(cycle % 2),
                         response_s=round(response, 3), active_s=round(elapsed, 3),
                         drift_m=round(drift, 5), threads=process.num_threads(),
                         rss_mb=round(process.memory_info().rss / 1048576, 1)))
        (folder / "active.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        print("QA active", rows[-1], flush=True)
    summary = dict(duration_s=round(time.monotonic()-started, 2), simulation_s=c.robot.getTime()-initial,
                   passed=len(rows), total=cycles, peak_rss_mb=max(r["rss_mb"] for r in rows),
                   max_drift_m=max(r["drift_m"] for r in rows), microphone=False,
                   input="decoded synthetic question and stop, injected route instructions")
    (folder / "active-summary.json").write_text(json.dumps(summary), encoding="utf8")
    print("QA active endurance", summary, flush=True)
