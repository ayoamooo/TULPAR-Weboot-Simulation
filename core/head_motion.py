"""Head servo targets in radians. Positive yaw looks left, positive pitch down."""

import math


class HeadMotion:
    LIMITS = (0.49, 0.19)
    SPEEDS = (1.08, 0.76)
    # Forward-facing sensor pose at rest; speech and gaze share the same neck.
    AIM = {"left": (0.48, 0), "right": (-0.48, 0), "up": (0, -0.18),
           "down": (0, 0.17), "forward": (0, 0)}

    def __init__(self, *, natural_cues=False):
        self.natural_cues = natural_cues
        self.angles = (0., 0.)
        self.velocities = (0., 0.)
        self.last_time = None
        self.speech_start = None
        self.aim = None
        self.gesture = None
        self.route_aim = None
        self.attention = 0.
        self.idle_since = None
        self.reply_aim = None

    def signal(self, action, now):
        self.aim = None
        self.gesture = (action, now)

    def glance(self, now):
        """Briefly turn back towards the listener when delivering a reply."""
        self.gesture = None
        if self.natural_cues:
            self.aim = ((self.angles[0] * .18, -.072), now + .74)
        else:
            self._glance_side = -getattr(self, "_glance_side", -1.0)
            self.aim = ((0.10 * self._glance_side, -0.03), now + 0.85)
        self.reply_aim = self.aim

    def finish_reply(self):
        """Release automatic emphasis without cancelling a requested look or nod."""
        if self.aim is self.reply_aim:
            self.aim = None
        self.reply_aim = None
        self.speech_start = None

    def look(self, direction, now):
        self.gesture = None
        self.aim = (self.AIM[direction], now + 3.5)

    def eye_lead(self, now):
        """Aim the eyes first, then ease them back as the neck catches up."""
        aim = self.aim if self.aim and now < self.aim[1] else self.route_aim
        if aim is None or now >= aim[1]:
            return 0., 0.
        return tuple(max(-1., min(1., (goal - angle) / limit))
                     for goal, angle, limit in zip(aim[0], self.angles, self.LIMITS))

    def sample(self, now, emotion, *, speaking=False, waving=False, locked=False,
               navigating=False, bearing=None, thinking=False, emphasis=0.0, listening=False,
               presentation=None):
        if not math.isfinite(now):
            return self.angles
        dt = 0 if self.last_time is None else min(0.064, max(0, now - self.last_time))
        self.last_time = now
        self.route_aim = None
        if self.aim and now >= self.aim[1]:
            self.aim = None
        if self.gesture and now - self.gesture[1] >= 1.65:
            self.gesture = None
        if (locked or navigating or self.gesture or self.aim or waving or speaking or thinking
                or listening or emotion != "neutral"):
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        if locked:
            self.gesture = self.aim = self.speech_start = None
            self.attention = 0.
            self.velocities = (0., 0.)
            return self.angles
        if not speaking:
            self.speech_start = None
        elif self.speech_start is None:
            self.speech_start = now
        pursuit = 9.
        attending = False
        if navigating:
            self.gesture = self.aim = None
            yaw = bearing if bearing is not None and math.isfinite(bearing) else 0.
            pitch = 0.055 if bearing is not None else 0.
            if self.natural_cues:
                # Lead the base through a corner. Avoid reversing the gaze
                # at the +/-pi seam until the chassis has picked a side.
                if abs(yaw) > 2.85 and abs(self.angles[0]) > .12:
                    yaw = math.copysign(abs(yaw), self.angles[0])
                yaw = .33 * math.tanh(yaw * 1.65)
                pitch = .025 * abs(yaw) / .33
                self.route_aim = ((yaw, pitch), now + .12)
        elif self.gesture and 0 <= now - self.gesture[1] < 1.65:
            elapsed = now - self.gesture[1]
            beat = math.sin(elapsed * 2 * math.pi / 0.825)
            if self.natural_cues:
                # The first dip carries the movement. A smaller recovery
                # dip avoids two identical cycles and leaves the camera level.
                t = min(1., elapsed / 1.65)
                beat = (
                    math.sin(2 * math.pi * (2.15*t - .15*t*t))
                    * (1.0 - .36*t)
                    * min(1., elapsed / .13, max(0., (1.65 - elapsed) / .32))
                )
            if self.gesture[0] == "nod":
                yaw, pitch = 0., 0.04 + 0.15 * beat
            else:
                yaw, pitch = 0.26 * beat, 0.
        elif self.aim and now < self.aim[1]:
            yaw, pitch = self.aim[0]
        elif presentation and self.natural_cues and speaking and not waving:
            yaw, pitch = presentation.yaw, -.025 + .035 * presentation.lift
            self.route_aim = ((yaw, pitch), now + .12)
        else:
            # A slight glance while listening. Keep both markers in view at rest.
            yaw = 0.065 * math.sin(now * 1.32) + 0.032 * math.sin(now * 0.53)
            if self.natural_cues:
                # Keep attention forward between turns. Explicit glances
                # and task changes provide the larger, purposeful movement.
                yaw = .012 * math.sin(now * .82) + .009 * math.sin(now * .39)
                if self.idle_since is not None:
                    # No cyclic servo movement when the room stays quiet.
                    yaw *= math.exp(-max(0., now - self.idle_since) / 1.3)
            pitch = {"sad": 0.14, "sleepy": 0.15, "surprised": -0.13,
                     "happy": -0.06, "angry": 0.055, "love": -0.09}.get(emotion, 0)
            if waving:
                yaw, pitch = 0.02, -0.105
                if self.natural_cues:
                    # Establish the greeting before the first speech beat.
                    # Keep the same velocity cap and critically damped pursuit.
                    pitch = -.125
                    pursuit = 12.
            elif thinking or emotion == "thinking":
                yaw, pitch = -0.23, -0.14
                if self.natural_cues:
                    # Let the eyes return towards the speaker during a long wait.
                    yaw += .054 * (1 + math.sin(now * 1.7))
                    pitch += .025 * (1 + math.sin(now * 1.3))
            elif listening and self.natural_cues and not speaking:
                # Settle towards the operator only while voice activity is present.
                yaw, pitch = 0., -.055
                attending = True
                pursuit = 10.
            if speaking and self.natural_cues:
                # Match the arm emphasis to the speech cues, with smaller
                # head movements than the separate nod gesture.
                amplitude = .012 if waving else .068
                pitch += amplitude * max(0., min(1., emphasis))
            elif speaking:
                t = now - self.speech_start
                pitch += 0.086 * math.sin(6.1 * t) * math.exp(-1.25 * t) + 0.026 * math.sin(4.4 * t)
                yaw += 0.08 * math.sin(2.15 * t)
        # A quick acknowledgement, then a longer release across short gaps in a word.
        if navigating or (self.aim and now < self.aim[1]):
            self.attention = 0.
        else:
            self.attention += (float(attending) - self.attention) * (
                1 - math.exp(-dt / (.075 if attending else .24)))
        # Critically damped pursuit, with independent joint limits and speed caps.
        angles, velocities = [], []
        for angle, velocity, goal, limit, peak in zip(
                self.angles, self.velocities, (yaw, pitch), self.LIMITS, self.SPEEDS):
            if (self.natural_cues and self.idle_since is not None and now - self.idle_since > 4.
                    and abs(angle) < .001 and abs(velocity) < .005):
                angles.append(0.)
                velocities.append(0.)
                continue
            goal = max(-limit, min(limit, goal))
            velocity += (pursuit**2 * (goal - angle) - 2 * pursuit * velocity) * dt
            velocity = max(-peak, min(peak, velocity))
            angles.append(max(-limit, min(limit, angle + velocity * dt)))
            velocities.append(velocity)
        self.angles = tuple(angles)
        self.velocities = tuple(velocities)
        return self.angles
