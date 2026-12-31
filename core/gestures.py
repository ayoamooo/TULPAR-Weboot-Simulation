"""Shoulder lifts and independent wrist rotations for the Webots robot."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Presentation:
    """A speech-bound glance and open palm. Positive bearings are to the robot's left."""

    yaw: float
    lift: float
    side: float

    @classmethod
    def at(cls, bearing, elapsed):
        if (bearing is None or not math.isfinite(bearing) or abs(bearing) > math.pi / 2
                or not 0 <= elapsed < 1.8):
            return None

        def ease(t):
            t = max(0., min(1., t))
            return t * t * (3. - 2. * t)

        # The gaze leads the hand and releases first. Close to centre both
        # palms share the gesture, avoiding a flip at the centre line.
        yaw = .42 * math.tanh(bearing / .42) * ease((1.55 - elapsed) / .53)
        lift = ease((elapsed - .12) / .46) * ease((1.8 - elapsed) / .61)
        return cls(yaw, lift, math.tanh(3.3 * bearing))


class GestureMotion:
    """Sample on the Webots controller thread using simulation time."""

    MAX_SPEED = 1.35
    WRIST_SPEED = 2.95
    REST = (0.54, 0.54)
    POSES = {
        "neutral": REST,
        "happy": (0.16, 0.24),
        "sad": (0.68, 0.68),
        "surprised": (-0.17, -0.12),
        "angry": (0.32, 0.32),
        "sleepy": (0.70, 0.70),
        "wink": (0.25, 0.51),
        "love": (0.12, 0.12),
        "thinking": (0.36, 0.56),
    }

    def __init__(self, *, natural_cues=False):
        self.angles = self.REST
        self.natural_cues = natural_cues
        self.last_time = None
        self.speech_time = None
        self.wave_time = None
        self.wave_side = "right"
        self.wrists = (0., 0.)
        self.wrist_accent = 0.

    def sample(self, time_s, emotion, *, speaking=False, waving=False, locked=False, emphasis=0.0,
               navigating=False, accent=0., presentation=None):
        if not math.isfinite(time_s):
            return self.angles
        dt = 0.0 if self.last_time is None else max(0.0, min(0.1, time_s - self.last_time))
        self.last_time = time_s
        if locked:
            self.speech_time = self.wave_time = None
            self.wrist_accent = 0.
            return self.angles
        if self.natural_cues and navigating:
            # Fold the hands close during a turn, even if announcing a new
            # destination. Don't continue a speech gesture across a replan.
            speaking = waving = False
            emotion = "neutral"
        left, right = self.POSES.get(emotion, self.REST)
        accent = max(-1., min(1., accent)) if math.isfinite(accent) else 0.
        if speaking and not waving:
            self.speech_time = 0.0 if self.speech_time is None else self.speech_time + dt
            if self.natural_cues:
                # One open hand leads each accent. The other follows with
                # a smaller movement. Between accents return to the pose.
                left -= max(.19 * -accent, .045 * accent)
                right -= max(.19 * accent, .045 * -accent)
            else:
                beat = (0.025 + 0.07 * emphasis) * math.sin(5.0 * self.speech_time)
                left += beat
                right -= 0.6 * beat
        else:
            self.speech_time = None
        # Rotate the palms towards each other for a welcome or a surprised pose.
        roll = {"happy": 0.76, "love": 1.15, "surprised": 1.30,
                "sad": 0.06, "thinking": 0.65}.get(emotion, 0.24)
        # At rest the neutral pose has no transition of its own. Open the
        # palms once on the first syllable and ease back over half a second.
        if emotion == "neutral" and self.speech_time is not None and self.speech_time < .48:
            roll += .16 * math.sin(math.pi * self.speech_time / .48) ** 2
        wrists = (-roll, roll)
        if self.natural_cues and speaking and not waving:
            # The wrist follows the shoulder rather than peaking with it.
            follow = self.wrist_accent
            self.wrist_accent = follow + (accent - follow) * (1 - math.exp(-dt / .085))
            wrists = (-min(1.36, roll + .37 * max(0., -self.wrist_accent)),
                      min(1.36, roll + .37 * max(0., self.wrist_accent)))
        else:
            self.wrist_accent = 0.
        if waving:
            # Lift before waving, independent of how long the simulation has run.
            self.wave_time = 0. if self.wave_time is None else self.wave_time + dt
            beat = max(0., self.wave_time - 0.8) * 7.0
            left = -0.53 - 0.16 * math.sin(beat)
            right = self.REST[1]
            wrists = (-0.94 + 0.38 * math.sin(beat + 0.45), 0.24)
            if self.natural_cues:
                # Raise, sweep from the wrist, then begin to lower before
                # the controller releases the wave. Mirror the same profile.
                progress = max(0., min(1., (self.wave_time - .68) / 1.36))
                envelope = math.sin(math.pi * progress) ** .6
                sweep = 3.5 * math.pi * progress
                lower = min(1., max(0., (self.wave_time - 1.94) / .32))
                left = -.52 - .11 * envelope * math.sin(sweep) + .26 * lower**2
                wrists = (-.93 + .46 * envelope * math.sin(sweep + .66) + .22 * lower, .24)
            if self.wave_side == "right":
                left, right = right, left
                wrists = (-wrists[1], -wrists[0])
        else:
            self.wave_time = None
        if self.natural_cues and presentation and speaking and not waving and not navigating:
            def present(old, target):
                return old + presentation.lift * (target - old)

            side = presentation.side
            left = present(left, .17 - .28 * side)
            right = present(right, .17 + .28 * side)
            wrists = (present(wrists[0], -.82 - .45 * side),
                      present(wrists[1], .82 - .45 * side))
        # Taper the last part of each movement without exceeding motor limits.
        def ease(old, target, cap):
            error = target - old
            step = min(cap, abs(error) * (1 - math.exp(-23 * dt)))
            if abs(error) < 0.0001 and abs(error) <= cap:
                return target
            return old + math.copysign(step, error)

        roll_step = self.WRIST_SPEED * dt
        self.wrists = tuple(ease(old, target, roll_step)
                            for old, target in zip(self.wrists, wrists))
        limit = self.MAX_SPEED * dt

        def advance(current, target):
            target = max(-0.75, min(0.75, target))
            return ease(current, target, limit)

        self.angles = (advance(self.angles[0], left), advance(self.angles[1], right))
        return self.angles
