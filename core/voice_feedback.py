"""Small half-duplex guard for speech captured from TULPAR's own speaker."""

import re

from core.command_policy import parse_spoken_command


SAFETY_ACTIONS_DURING_SPEECH = frozenset({"stop", "emergency_on"})


def format_recent_transcript(
    transcript: str | None,
    heard_at: float | None,
    now: float,
    *,
    available: bool = True,
    visible_for_s: float = 8.0,
    max_chars: int = 88,
) -> str:
    """Format a transient on-screen recognition status without persisting speech."""
    if not available:
        return "MICROPHONE: unavailable"
    if (
        transcript
        and heard_at is not None
        and 0 <= now - heard_at <= visible_for_s
    ):
        cleaned = " ".join(str(transcript).split())
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars - 3].rstrip() + "..."
        return f"HEARD: {cleaned}"
    return "MICROPHONE: listening"


def estimate_robot_speech_duration_s(text: str) -> float:
    """Return a bounded half-duplex window for a queued TTS utterance.

    Some Webots Windows TTS backends can leave ``Speaker.isSpeaking()`` set
    after playback has ended. This estimate prevents stale status from muting
    the microphone indefinitely while still suppressing likely acoustic echo.
    """
    word_count = len(text.split())
    return min(30.0, max(0.8, word_count / 2.8 + 0.7))


def should_suppress_during_robot_speech(
    transcript: str,
    speaker_is_speaking: bool,
    seconds_since_speech: float | None,
    quiet_window_s: float = 0.8,
    last_utterance: str | None = None,
    echo_window_s: float = 12.0,
) -> bool:
    """Ignore likely speaker echo, but always keep immediate safety voice commands.

    A Windows microphone may deliver TULPAR's own words after Webots reports
    speaker playback complete. Match a recent transcript against the last TTS
    text as well as using the short timing guard; this avoids silencing a human
    for a long fixed interval after every reply.
    """
    decision = parse_spoken_command(transcript)
    if decision.action in SAFETY_ACTIONS_DURING_SPEECH:
        return False
    if decision.action == "emergency_off" and not speaker_is_speaking:
        return seconds_since_speech is not None and seconds_since_speech < quiet_window_s
    if (
        last_utterance
        and seconds_since_speech is not None
        and 0 <= seconds_since_speech < echo_window_s
        and _matches_recent_robot_utterance(transcript, last_utterance)
    ):
        return True
    if transcript.strip().lower() in {"pause", "hold on", "wait", "pause the task"}:
        return False
    return speaker_is_speaking or (
        seconds_since_speech is not None
        and 0 <= seconds_since_speech < quiet_window_s
    )


def _matches_recent_robot_utterance(transcript: str, last_utterance: str) -> bool:
    heard = re.findall(r"[a-z0-9']+", transcript.casefold())
    spoken = re.findall(r"[a-z0-9']+", last_utterance.casefold())
    if len(heard) < 2 or not spoken:
        return False
    if len(heard) <= len(spoken):
        for start in range(len(spoken) - len(heard) + 1):
            if spoken[start:start + len(heard)] == heard:
                return True
    overlap = len(set(heard) & set(spoken)) / len(set(heard))
    return overlap >= 0.6
