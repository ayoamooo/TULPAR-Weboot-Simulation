"""Volatile microphone level, capture quality and turn timing for the operator."""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic


@dataclass(frozen=True)
class Level:
    at: float
    db: float
    last_input: float
    last_clip: float
    last_gap: float
    blocks: int
    voiced: int
    clipped: int
    gaps: int

    def since(self, prior):
        return {name: getattr(self, name) - getattr(prior, name)
                for name in ("blocks", "voiced", "clipped", "gaps")}


class InputMeter:
    """One producer publishes immutable numbers. Never retain the PCM or decoded words."""

    def __init__(self):
        self.latest = Level(-math.inf, -90., -math.inf, -math.inf, -math.inf, 0, 0, 0, 0)

    def observe(self, pcm, at, *, voiced=False, gap=False):
        if not pcm or len(pcm) % 2 or not math.isfinite(at):
            return
        samples = memoryview(pcm).cast("h")
        peak = max(abs(min(samples)), max(samples))
        old = self.latest
        dt = max(0., at - old.at)
        clipped = peak >= 32700
        raw = 20 * math.log10(max(1, peak) / 32768.)
        # Quick attack, 26 dB/s decay. Distinguish a silent stream from no callbacks.
        self.latest = Level(at, max(-90., raw, old.db - dt * 26.),
                            at if peak > 1 else old.last_input,
                            at if clipped else old.last_clip,
                            at if gap else old.last_gap,
                            old.blocks + 1, old.voiced + int(voiced),
                            old.clipped + int(clipped), old.gaps + int(gap))

    def read(self, now, *, recovering=False, active=False):
        sample = self.latest
        if not sample.blocks:
            return "starting", None
        if now - sample.at > .8:
            return "stalled", None
        if recovering or now - sample.last_gap < 1.5:
            status = "gap"
        elif now - sample.last_clip < .85:
            status = "peak"
        elif now - sample.last_input > 2. and sample.blocks >= 100:
            status = "silent"
        else:
            status = "hearing" if active else "ready"
        return status, round(sample.db)


def voice_status(controller, *, now=None):
    """Return only categorised live status and numeric playback measurements."""
    mic = getattr(controller, "voice_listener", None)
    meter = getattr(mic, "meter", None)
    if not controller.voice_input_active:
        phase = getattr(mic, "connection", "off")
        return {"state": phase if phase in ("starting", "retry") else "off"}
    if not isinstance(meter, InputMeter):
        return {"state": "off"}
    state, peak = meter.read(monotonic() if now is None else now, recovering=mic.recovering,
                             active=getattr(getattr(mic, "voice_gate", None), "active", False))
    decoder = "vosk"
    if mic.second_pass and not mic.second_pass.closed:
        decoder = "whisper" if mic.second_pass.ready else "warming"
    result = {"state": state, "peak_dbfs": peak, "decoder": decoder}
    timing = getattr(controller, "last_voice_timing", None)
    if isinstance(timing, dict):
        # A decoder without an endpoint has no measured speech-end latency.
        key = "voice_to_playback_s"
        total = timing.get(key)
        if type(total) in (float, int) and 0 <= total < 3600:
            label = "from_voice_s" if timing.get("anchor") == "last_vad_voice" else "from_decode_s"
            result[label] = round(total, 3)
    return result
