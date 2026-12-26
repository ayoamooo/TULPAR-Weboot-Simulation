"""Volatile timestamps carried with interactive speech. Logs use numbers only."""
from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class AddressCue:
    """An early playback-only hint. This event cannot authorise an action."""
    captured_at: float
    name: str


@dataclass(frozen=True)
class TimedTranscript:
    transcript: object
    last_voiced_at: float
    endpoint_at: float | None
    recognised_at: float
    decoder: str

    def measurements(self, dispatched_at, spoken_at):
        anchor = self.last_voiced_at if self.endpoint_at is not None else self.recognised_at
        return {
            "decoder": self.decoder,
            "anchor": "last_vad_voice" if self.endpoint_at is not None else "recognition",
            "voice_to_playback_s": round(spoken_at - anchor, 3),
            "endpoint_s": round(self.endpoint_at - anchor, 3) if self.endpoint_at is not None else None,
            "recognition_s": round(self.recognised_at - anchor, 3),
            "turn_to_dispatch_s": round(dispatched_at - self.recognised_at, 3),
            "speaker_s": round(spoken_at - dispatched_at, 3),
        }


def timed(transcript, timestamps, decoder):
    if timestamps is None:
        return transcript
    last_voiced, endpoint = timestamps
    return TimedTranscript(transcript, last_voiced, endpoint, monotonic(), decoder)
