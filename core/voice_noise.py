"""Optional causal suppression of stationary background sound in interactive mode.

A stable quiet half second establishes a noise estimate. Alternating frames
overlap by 50%. No speech samples leave this object beyond the filtered PCM.
"""

from collections import deque
import math
from core.voice_activity import FRAME_BYTES


class StationaryNoise:
    """Estimate environmental noise from low-variance frames, never from a loud peak."""

    def __init__(self):
        import numpy as np
        self.np = np
        self.window = np.sin(np.pi * (np.arange(FRAME_BYTES) + .5) / FRAME_BYTES)
        self.levels = deque(maxlen=25)
        self.floor = 0.
        self.profile = self.previous = self.tail = None
        self.release = 0
        self.below_floor = 0
        self.speech_peak = 0.
        self.gain = 1.

    def lift(self, samples, rms):
        """Raise quiet speech without raising sustained noise or clipping peaks."""
        np = self.np
        self.speech_peak = max(rms, self.speech_peak * .976)
        threshold = max(42., self.floor * 2.5)
        target = (min(4., 1650. / self.speech_peak) if rms > threshold else 1.)
        target = max(1., target)
        peak = float(np.max(np.abs(samples)))
        limit = max(1., 30900. / max(1., peak))
        # Let gain build over syllables. A loud onset preempts the ramp.
        old = min(limit, self.gain)
        new = min(limit, old + (target - old) * (.38 if target > old else .65))
        self.gain = new if new > 1.015 else 1.
        if old == self.gain == 1.:
            return samples
        return samples * np.linspace(old, self.gain, len(samples))

    def process(self, frame):
        if len(frame) != FRAME_BYTES:
            raise ValueError("Unexpected microphone frame length")
        np = self.np
        x = np.frombuffer(frame, dtype="<i2").astype(np.float64)
        rms = math.sqrt(float(x @ x) / len(x))
        self.below_floor = self.below_floor + 1 if rms < .45 * self.floor else 0
        if self.below_floor == 3:
            # The fan stopped or input gain changed. Drop the old estimate
            # promptly so it cannot mask the next quiet speaker.
            self.floor = 0.
            self.previous = self.profile = self.tail = None
            self.levels.clear()
        self.levels.append(rms)
        # Do not initialise on an utterance. Voice levels normally vary
        # much more over 500 ms than air flow or electronic noise.
        stable = len(self.levels) == self.levels.maxlen and max(self.levels) <= 1.32 * min(self.levels) + 2.
        if stable:
            candidate = sum(self.levels) / len(self.levels)
            if candidate < 35. or candidate > 3200.:
                self.floor = 0.
                self.previous = self.profile = self.tail = None
            elif self.previous is None:
                self.previous = x
                self.floor = candidate
                self.tail = np.zeros_like(x)
                self.release = 0
            else:
                self.floor += .2 * (candidate - self.floor)
        if self.previous is None:
            raised = self.lift(x, rms)
            return frame if raised is x else np.rint(raised).astype("<i2").tobytes()

        spectrum = np.fft.rfft(self.window * np.concatenate((self.previous, x)))
        power = np.abs(spectrum) ** 2
        quiet = max(rms, self.levels[-2]) < self.floor * 1.25
        if self.profile is None:
            self.profile = np.full_like(power, self.floor ** 2 * len(x))
        if quiet:
            self.profile += .08 * (power - self.profile)
        # A floor on spectral gain preserves consonants. Reduce stationary
        # tails smoothly once several adjacent frames agree that speech ended.
        self.release = self.release + 1 if quiet else 0
        gain = np.sqrt(np.clip(1. - .85 * self.profile / (power + 1.), .15, 1.))
        filtered = np.fft.irfft(spectrum * gain) * self.window
        out = filtered[:len(x)] + self.tail
        self.previous, self.tail = x, filtered[len(x):]
        if self.release > 4:
            out *= max(.025, .5 ** (self.release - 4))
        if self.floor < 100.:
            out = self.lift(out, math.sqrt(float(out @ out) / len(out)))
        else:
            self.gain = 1.
        return np.clip(np.rint(out), -32768, 32767).astype("<i2").tobytes()
