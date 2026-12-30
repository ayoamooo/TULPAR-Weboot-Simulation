"""Frame-based voice activity gating before offline speech recognition."""

from collections import deque
from dataclasses import dataclass


SAMPLE_RATE = 16_000
FRAME_DURATION_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_DURATION_MS // 1000 * 2


@dataclass(frozen=True)
class VoiceActivityUpdate:
    frames: tuple[bytes, ...]
    started: bool = False
    ended: bool = False
    voiced: bool = False
    early: bool = False


class VoiceActivityGate:
    """Pass likely speech to the recogniser and discard idle background audio.

    Up to 320 ms of pre-roll preserves the beginning of an utterance. At least
    240 ms of speech decisions among those sixteen frames must open the gate;
    this avoids waking the recogniser on short background transients. Twenty-
    four consecutive non-speech frames (480 ms) close it after passing trailing
    silence to Vosk's endpoint detector.
    """

    def __init__(
        self,
        vad,
        sample_rate: int = SAMPLE_RATE,
        frame_bytes: int = FRAME_BYTES,
        pre_roll_frames: int = 16,
        activation_speech_frames: int = 12,
        release_silence_frames: int = 24,
        query_silence_frames: int = 20,
    ):
        if pre_roll_frames < activation_speech_frames:
            raise ValueError("Pre-roll must contain at least the activation frame count.")
        if min(activation_speech_frames, release_silence_frames, query_silence_frames) < 1:
            raise ValueError("Voice activity frame thresholds must be positive.")
        self.vad = vad
        self.sample_rate = sample_rate
        self.frame_bytes = frame_bytes
        self.pre_roll_frames = pre_roll_frames
        self.activation_speech_frames = activation_speech_frames
        self.release_silence_frames = release_silence_frames
        self.query_silence_frames = min(query_silence_frames, release_silence_frames)
        self.read_only_end = False
        self._pre_roll = deque(maxlen=pre_roll_frames)
        self.active = False
        self.last_frame_voiced = False
        self._silence_frames = 0

    def process(self, frame: bytes) -> VoiceActivityUpdate:
        if len(frame) != self.frame_bytes:
            raise ValueError(
                f"Expected a {self.frame_bytes}-byte audio frame; received {len(frame)} bytes."
            )
        is_speech = self.vad.is_speech(frame, self.sample_rate)
        self.last_frame_voiced = is_speech
        if not self.active:
            self._pre_roll.append((frame, is_speech))
            if sum(1 for _, speech in self._pre_roll if speech) < self.activation_speech_frames:
                return VoiceActivityUpdate(())
            self.active = True
            self._silence_frames = 0
            buffered = tuple(audio for audio, _ in self._pre_roll)
            self._pre_roll.clear()
            return VoiceActivityUpdate(buffered, started=True, voiced=True)

        if is_speech:
            self._silence_frames = 0
            self.read_only_end = False
        else:
            self._silence_frames += 1
        # End a complete read-only question sooner. Only a final decode
        # can be dispatched, and the next speech frame cancels the hint.
        release = self.query_silence_frames if self.read_only_end else self.release_silence_frames
        if self._silence_frames >= release:
            self.active = False
            self.read_only_end = False
            self._silence_frames = 0
            self._pre_roll.clear()
            return VoiceActivityUpdate((frame,), ended=True, early=release < self.release_silence_frames)
        return VoiceActivityUpdate((frame,), voiced=is_speech)
