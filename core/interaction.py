"""Common interaction events with measured output onsets.

One interaction groups a response channel set (gaze, face, arm, speech and
movement). Dispatch is recorded when the controller sends a command. Onsets
are recorded later from measured signals: rendered display frames, joint
sensors, Webots speaker playback and wheel motion. Simulation time and wall
time stay separate. No audio, transcripts or replies are stored.
"""

from collections import deque
import math

CHANNELS = ("gaze", "face", "arm", "speech", "movement")
JOINT_NAMES = (
    "neck_yaw",
    "neck_pitch",
    "left_shoulder",
    "right_shoulder",
    "left_wrist",
    "right_wrist",
)
CHANNEL_JOINTS = {"gaze": (0, 1), "arm": (2, 3, 4, 5)}
DEFAULT_JOINT_ONSET_RAD = 0.035
DEFAULT_MOTION_ONSET_RAD_S = 0.05
DEFAULT_EXPIRE_S = 6.0


def _finite(values):
    return bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


class InteractionRecorder:
    """Track dispatch and measured onset for a bounded recent interaction history."""

    def __init__(
        self,
        *,
        joint_onset_rad=DEFAULT_JOINT_ONSET_RAD,
        motion_onset_rad_s=DEFAULT_MOTION_ONSET_RAD_S,
        expire_s=DEFAULT_EXPIRE_S,
        max_recent=24,
    ):
        if joint_onset_rad <= 0 or motion_onset_rad_s <= 0 or expire_s <= 0 or max_recent < 1:
            raise ValueError("interaction thresholds and history size must be positive")
        self.joint_onset_rad = joint_onset_rad
        self.motion_onset_rad_s = motion_onset_rad_s
        self.expire_s = expire_s
        self.recent = deque(maxlen=max_recent)
        self.active = None
        self.counter = 0

    def start(self, kind, sim_time, wall_time, *, joints=None, face_signature="", speaker=False):
        if not math.isfinite(sim_time) or not math.isfinite(wall_time):
            return None
        if self.active is not None:
            self.finish(sim_time, wall_time, reason="superseded")
        self.counter += 1
        record = {
            "id": self.counter,
            "kind": kind,
            "started_sim": float(sim_time),
            "started_wall": float(wall_time),
            "dispatch": {},
            "onset": {},
            "joints_at_start": tuple(joints) if _finite(joints) else None,
            "face_signature": str(face_signature),
            "speaker_at_start": bool(speaker),
            "finished": False,
        }
        self.active = record
        return record

    def dispatch(self, channel, sim_time, wall_time, *, joints=None, **meta):
        """Record a controller command for a channel; start an interaction if needed."""
        if channel not in CHANNELS:
            raise ValueError(f"unknown interaction channel: {channel}")
        if self.active is None or self.active["finished"]:
            self.start("response", sim_time, wall_time, joints=joints)
        if self.active is None:
            return None
        if channel in self.active["dispatch"]:
            # Two independent outputs on the same channel belong to new events.
            self.finish(sim_time, wall_time, reason="superseded")
            self.start("response", sim_time, wall_time, joints=joints)
        record = self.active
        baseline = None
        if channel in CHANNEL_JOINTS and _finite(joints):
            baseline = tuple(joints)
        record["dispatch"][channel] = {
            "sim": float(sim_time),
            "wall": float(wall_time),
            "meta": dict(meta),
            "joints": baseline,
        }
        return record

    def _onset(self, channel, sim_time, wall_time, **signal):
        record = self.active
        if record is None or record["finished"]:
            return None
        if channel not in record["dispatch"] or channel in record["onset"]:
            return None
        command = record["dispatch"][channel]
        wall_time = float(wall_time)
        event = {
            "interaction_id": record["id"],
            "kind": record["kind"],
            "channel": channel,
            "sim_time": float(sim_time),
            "wall_time": wall_time,
            "dispatch_sim": command["sim"],
            "dispatch_wall": command["wall"],
            "latency_s": round(float(sim_time) - command["sim"], 4),
            "wall_latency_s": round(wall_time - command["wall"], 4),
            **signal,
        }
        record["onset"][channel] = event
        return event

    def observe_face(self, signature, sim_time, wall_time):
        """A new frame was written to the Webots display after dispatch."""
        record = self.active
        if record is None or record["finished"]:
            return None
        if "face" not in record["dispatch"] or "face" in record["onset"]:
            return None
        before = record["dispatch"]["face"]["meta"].get(
            "signature", record["face_signature"]
        )
        if before and signature == before:
            return None
        return self._onset(
            "face", sim_time, wall_time, signal="display_frame", frame=str(signature)
        )

    def observe_joints(self, joints, sim_time, wall_time):
        """Detect measured joint movement after dispatch for gaze and arm channels."""
        record = self.active
        if record is None or record["finished"] or not _finite(joints):
            return []
        events = []
        for channel, indexes in CHANNEL_JOINTS.items():
            if channel not in record["dispatch"] or channel in record["onset"]:
                continue
            baseline = record["dispatch"][channel]["joints"] or record["joints_at_start"]
            if baseline is None or len(baseline) < max(indexes) + 1:
                continue
            peak_index, peak_delta = None, 0.0
            for index in indexes:
                delta = abs(joints[index] - baseline[index])
                if delta > peak_delta:
                    peak_index, peak_delta = index, delta
            if peak_index is None or peak_delta < self.joint_onset_rad:
                continue
            event = self._onset(
                channel,
                sim_time,
                wall_time,
                signal="joint_sensor",
                joint=JOINT_NAMES[peak_index],
                delta_rad=round(peak_delta, 4),
                measured_rad=round(joints[peak_index], 4),
            )
            if event:
                events.append(event)
        return events

    def observe_speaker(self, speaking, sim_time, wall_time):
        """Webots reports active speaker playback after dispatch."""
        if not speaking:
            return None
        return self._onset("speech", sim_time, wall_time, signal="speaker_playback")

    def observe_motion(self, speed_rad_s, sim_time, wall_time):
        """Measured wheel speed passes the motion threshold after dispatch."""
        if not math.isfinite(speed_rad_s) or abs(speed_rad_s) < self.motion_onset_rad_s:
            return None
        return self._onset(
            "movement",
            sim_time,
            wall_time,
            signal="wheel_sensor",
            wheel_speed_rad_s=round(abs(speed_rad_s), 4),
        )

    def summary(self, record, wall_time=None, reason="completed"):
        channels = {}
        for channel in CHANNELS:
            dispatched = channel in record["dispatch"]
            onset = record["onset"].get(channel)
            channels[channel] = {
                "dispatched": dispatched,
                "onset": onset is not None,
                "offset_s": (round(onset["sim_time"] - record["started_sim"], 4)
                             if onset else None),
                "latency_s": onset["latency_s"] if onset else None,
                "wall_latency_s": onset["wall_latency_s"] if onset else None,
            }
        # A per-channel delay is relative to its own dispatch. Coordination
        # requires a shared clock, including gaps between dispatches.
        missing = sorted(record["dispatch"].keys() - record["onset"].keys())
        def timing(clock, start):
            times = [event[clock] for event in record["onset"].values()]
            first = round(min(times) - record[start], 6) if times else None
            spread = (round(max(times) - min(times), 6)
                      if not missing and len(times) > 1 else None)
            return first, spread

        first, spread = timing("sim_time", "started_sim")
        wall_first, wall_spread = timing("wall_time", "started_wall")
        return {
            "interaction_id": record["id"],
            "kind": record["kind"],
            "reason": reason,
            "started_sim": round(record["started_sim"], 4),
            "duration_s": (
                round(float(record["finished_sim"]) - record["started_sim"], 4)
                if "finished_sim" in record else None
            ),
            "channels": channels,
            "missing_channels": missing,
            "response_time_s": first,
            "wall_response_time_s": wall_first,
            "wall_onset_spread_s": wall_spread,
            "onset_spread_s": spread,
            "within_response_2s": None if first is None else first <= 2.0,
            "within_spread_0_25s": None if spread is None else spread <= 0.25,
        }

    def finish(self, sim_time, wall_time=None, reason="completed"):
        record = self.active
        if record is None:
            return None
        record["finished"] = True
        record["finished_sim"] = float(sim_time)
        result = self.summary(record, wall_time, reason)
        self.recent.append(result)
        self.active = None
        return result

    def tick(self, sim_time):
        """Finish an interaction that has outlived the observation window."""
        record = self.active
        if record is None:
            return None
        if record["dispatch"] and record["dispatch"].keys() == record["onset"].keys():
            return self.finish(sim_time)
        if float(sim_time) - record["started_sim"] >= self.expire_s:
            return self.finish(sim_time, reason="expired")
        return None

    def snapshot(self):
        """Bounded status for read-only telemetry. Contains no text or audio."""
        current = None
        if self.active is not None:
            current = {
                "id": self.active["id"],
                "kind": self.active["kind"],
                "dispatch": sorted(self.active["dispatch"]),
                "onset": sorted(self.active["onset"]),
            }
        return {
            "active": current,
            "recent": list(self.recent)[-4:],
        }
