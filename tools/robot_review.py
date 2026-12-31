"""Measure actual Webots encoders and capture the robot in the unmodified room.

Run from the root with python -B tools/classroom_checks.py robot.
The controller for this check exists only in an isolated copy of the world.
"""
import json
import math
from pathlib import Path


def joint_summary(records):
    """Measure achieved motion from encoders, independently of the commands."""
    def phase(name):
        data = [row["joints"] for row in records if row["phase"] == name]
        assert len(data) > 10, name
        return data

    def spread(data):
        return max(max(axis) - min(axis) for axis in zip(*data))

    rest = phase("rest")[-30:]
    home = (0., 0., .54, .54, -.24, .24)
    speech = [row["joints"][2:4] for row in records
              if row["phase"] == "speech" and row["speaking"]]
    assert len(speech) >= 10, "speech playback never started"
    summary = {
        "right_lift_rad": .54 - min(row[3] for row in phase("wave")),
        "left_lift_rad": .54 - min(row[2] for row in phase("wave-left")),
        "other_arm_drift_rad": max(abs(.54 - row[axis]) for name, axis in
                                   (("wave", 2), ("wave-left", 3)) for row in phase(name)),
        "lock_drift_rad": spread(phase("lock")[5:]),
        "rest_error_rad": max(abs(x-y) for row in rest for x, y in zip(row, home)),
        "nod_span_rad": spread([row[1:2] for row in phase("nod")]),
        "speech_span_rad": spread(speech),
        "turn_lead_rad": max(abs(row[0]) for row in phase("turn")),
        "directed_lift_rad": min(max(row[other] - row[arm] for row in phase(name))
                                 for name, arm, other in (("present-left", 2, 3), ("present-right", 3, 2))),
        "directed_yaw_rad": min(max(row[0] for row in phase("present-left")),
                                max(-row[0] for row in phase("present-right"))),
        "presentation_drive": max(abs(r["wheel_speed"]) for r in records if r["phase"].startswith("present-")),
        "idle_drive_command": max(abs(row["wheel_speed"]) for row in records if row["phase"] == "rest"),
    }
    return {k: round(v, 5) for k, v in summary.items()}


def check_summary(summary):
    for axis in ("right_lift_rad", "left_lift_rad"):
        assert summary[axis] > .7, summary
    assert summary["other_arm_drift_rad"] < .03, summary
    assert summary["lock_drift_rad"] < .02, summary
    assert summary["rest_error_rad"] < .04, summary
    assert summary["nod_span_rad"] > .09, summary
    assert .045 < summary["speech_span_rad"] < .25, summary
    assert .13 < summary["turn_lead_rad"] < .36, summary
    assert summary["directed_lift_rad"] > .34 and summary["directed_yaw_rad"] > .28, summary
    assert summary["presentation_drive"] == 0, summary
    assert summary["idle_drive_command"] == 0, summary


def review(c, step, folder, tick):
    shots = Path(folder) / "renders"
    shots.mkdir()
    records = []
    images = {}
    assert c.camera_view == "welcome"
    limits = (.51, .21, .785, .785, 1.45, 1.45)

    def advance(label, frames):
        for _ in range(frames):
            tick(c, step)
            actual = tuple(sensor.getValue() for sensor in c.pose_sensors)
            assert all(math.isfinite(x) and abs(x) <= bound for x, bound in zip(actual, limits, strict=True)), actual
            records.append(dict(at=round(c.robot.getTime(), 4), phase=label,
                                joints=[round(x, 5) for x in actual],
                                command=[round(x, 5) for x in c.commanded_joints],
                                speaking=bool(c.last_speaker_playback_state),
                                wheel_speed=round(c.current_wheel_speed, 5)))

    def capture(label, offset=(1.48, -.48, .48), *, target_z=.22, fov=.96):
        pos = c.gps.getValues()
        c.camera_view = "review"
        c.viewpoint_fov.setSFFloat(fov)
        c._apply_viewpoint(tuple(a + b for a, b in zip(pos, offset)), (pos[0], pos[1], pos[2] + target_z))
        advance(label, 5)
        filename = shots / (label + ".png")
        c.robot.exportImage(str(filename), 100)
        images[label] = records[-1]["at"]
        advance(label, 4)

    def issue(words):
        c.dispatch_spoken_text(words, keyboard=True)

    advance("settle", 90)
    c.robot.exportImage(str(shots / "hero.png"), 100)
    images["hero"] = records[-1]["at"]
    c.set_camera_view()
    assert c.camera_view == "side"
    capture("front", (1.56, 0, .34))
    capture("three-quarter", (1.25, -.91, .63))
    capture("side", (0, 1.56, .34))
    capture("rear", (-1.42, .56, .59))
    capture("working-distance", (1.92, .74, .82), fov=.91)
    capture("visor", (.72, -.08, .46), target_z=.41, fov=.81)
    c.camera.saveImage(str(shots / "sensor.png"), 100)
    issue("look left")
    advance("look", 31)
    capture("look-left")
    issue("nod")
    advance("nod", 70)
    issue("wave with your right hand")
    assert c.action == "wave"
    advance("wave", 32)
    capture("wave")
    issue("emergency stop")
    advance("lock", 32)
    assert c.emergency_stop
    capture("held")
    issue("clear emergency stop")
    assert not c.emergency_stop
    advance("recovery", 100)
    issue("wave left")
    assert c.action == "wave"
    advance("wave-left", 37)
    capture("left-hand", (1.42, .66, .46))
    advance("lower", 194)
    assert c.emotion == "neutral", c.emotion
    c.say("Look at the two objects. Which one is closer to the window?")
    advance("speech", 40)
    capture("speech")
    advance("settle", 170)
    for side, key in (("left", "windows"), ("right", "door")):
        c.room.describe_position(key)
        advance("present-" + side, 29)
        capture("present-" + side, (1.36, 0, .45))
        advance("settle", 137)
    issue("stop")
    advance("after-stop", 80)
    assert c.emotion == "neutral" and not c.emergency_stop
    advance("rest", 160)
    assert c.head_motion.angles == (0., 0.) and c.head_motion.gesture is None
    c.set_camera_view("welcome")
    issue("face the windows")
    if c.room.proposed:
        issue("yes")
    assert c.room.drive.key == "windows"
    assert c.camera_view == "robot"
    for _ in range(380):
        advance("turn", 1)
        if not c.room.drive.key:
            break
    assert not c.room.drive.key
    advance("after turn", 65)
    for name in (*images, "sensor"):
        assert (shots / (name + ".png")).stat().st_size > 1000, name
    summary = joint_summary(records)
    result = {"frames": records, "shots": images, "summary": summary}
    (Path(folder) / "motion.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    check_summary(summary)
    print("QA measured motion", summary, flush=True)
    print("QA robot encoders", len(records), "frames", len(images), "views", flush=True)
