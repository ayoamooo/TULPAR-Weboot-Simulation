"""Small half-duplex guard for speech captured from TULPAR's own speaker."""

import math
import re

from core.command_policy import (
    RESUMPTIONS, is_affirmative, parse_spoken_command, speech_followup, strip_conversation_wake_word,
)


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


def speech_cues(text, *, rates=()):
    """Approximate articulation from the outgoing text, never from microphone audio.

    Weight vowel groups and clause boundaries. These are visual cues, not
    phoneme timestamps from the operating system's synthesiser.
    """
    timeline = []
    end = 0.0
    for index, word in enumerate(text.casefold().split()):
        groups = re.findall(r"[aeiouy]+", word) or ["e"]
        duration = (0.205 + 0.038 * min(len(word), 10)) / len(groups)
        if rates:
            duration /= rates[index]
        for group in groups:
            end += duration
            timeline.append((end, duration, 1.0 if set(group) & set("ao") else 0.68))
        if word.endswith((",", ".", "?", "!", ";", ":")):
            end += 0.16
    return tuple(timeline)


def accent_cues(cues):
    """Choose a stressed vowel per phrase, leaving quiet space between gestures."""
    anchors = []
    group = []
    last = 0.
    for end, duration, weight in cues:
        start = end - duration
        if group and (start - last > .1 or start - group[0][0] >= 1.12):
            anchors.append(max(group, key=lambda item: item[1]))
            group = []
        group.append((start + .5 * duration, math.sqrt(duration) * weight))
        last = end
    if group:
        anchors.append(max(group, key=lambda item: item[1]))
    result = []
    for centre, intensity in anchors:
        if result and centre - result[-1][0] < .86:
            continue
        result.append((centre, min(1., 1.5 * intensity)))
    return tuple(result)


def accent_at(accents, elapsed):
    """Anticipate a stressed syllable and let the hand settle after it."""
    for i, (centre, amplitude) in enumerate(accents):
        t = elapsed - centre
        if -.32 <= t <= .52:
            width = .32 if t < 0 else .52
            envelope = .5 + .5 * math.cos(math.pi * t / width)
            return (-1 if i % 2 else 1) * amplitude * envelope
    return 0.


def aperture_at(cues, elapsed):
    for end, duration, weight in cues:
        if elapsed < end:
            phase = (elapsed - end + duration) / duration
            return weight * math.sin(math.pi * phase) ** 2 if phase >= 0.0 else 0.0
    return 0.0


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
    if transcript.strip().lower() in {"pause", "hold on", "wait", "pause the task", "pass"}:
        return False
    return speaker_is_speaking or (
        seconds_since_speech is not None
        and 0 <= seconds_since_speech < quiet_window_s
    )


def addressed_interruption(transcript, last_utterance, *, active_destination=None, task_active=False):
    """Allow a new address or an explicit withdrawal of the active destination."""
    body = strip_conversation_wake_word(transcript)
    if body:
        # A short, complete question can be a new turn even if its subject
        # was in the previous answer. Never use this exception for motion.
        from core.classroom_plan import room_count_query
        if room_count_query(body):
            return not _matches_recent_robot_utterance(body, last_utterance or "")
    if (task_active or active_destination) and not any(q in transcript for q in '"“”‘'):
        from core.classroom_plan import cancels_travel, clean, replacement_request, revised_request
        from core.classroom_tour import CANCEL, EDIT_VERB, SKIP, tour_edit

        phrase = clean(body or transcript)
        if tour_edit(phrase):
            # "Skip the board" shares most of its words with the route readout.
            # The edit verb must also be present for that readout to be an echo.
            return not (EDIT_VERB.search(clean(last_utterance or ""))
                        and _matches_recent_robot_utterance(body or transcript, last_utterance or ""))
        if replacement_request(phrase):
            # "Go to the screen instead" can share every other word with
            # "Should I go to the screen or the board?".
            previous = clean(last_utterance or "")
            return not _matches_recent_robot_utterance(body or transcript, previous,
                                                       check_correction=True)
        if (CANCEL.fullmatch(phrase) or SKIP.fullmatch(phrase) or cancels_travel(phrase)
                or phrase in {"change of plans", "scratch that"}
                or (active_destination and revised_request(phrase, required_target=active_destination) is not None)):
            return not _matches_recent_robot_utterance(body or transcript, last_utterance or "")
    if not body:
        return False
    phrase = " ".join(re.findall(r"[a-z0-9']+", body.lower()))
    if is_affirmative(phrase) or phrase in RESUMPTIONS:
        return False
    if len(phrase.split()) < 4:
        # A short conversational turn is complete without padding words.
        # Keep unqualified destinations and actuation fragments behind the guard.
        from core.classroom_plan import conversation_question
        if not (speech_followup(phrase) or conversation_question(phrase)):
            return False
        if phrase == " ".join(re.findall(r"[a-z0-9']+", (last_utterance or "").lower())):
            return False
    if parse_spoken_command(phrase).action in {"emergency_off", "mode_floor", "mode_tabletop",
                                              "approach_operator"}:
        return False
    return not _matches_recent_robot_utterance(body, last_utterance or "")


def _matches_recent_robot_utterance(transcript: str, last_utterance: str, *,
                                     check_correction=False) -> bool:
    heard = re.findall(r"[a-z0-9']+", transcript.casefold())
    spoken = re.findall(r"[a-z0-9']+", last_utterance.casefold())
    if len(heard) < 2 or not spoken:
        return False
    if len(heard) <= len(spoken):
        for start in range(len(spoken) - len(heard) + 1):
            if spoken[start:start + len(heard)] == heard:
                return True
    # Common nouns and prepositions alone do not make a question an echo
    # of an answer. Quoted questions still match the exact-window test above.
    novel = set(heard).difference(spoken)
    if novel.intersection({"many", "count"}):
        from core.classroom_plan import room_count_query
        if room_count_query(transcript):
            return False
    if check_correction and novel.intersection({"instead", "actually", "rather", "meant"}):
        return False
    overlap = len(set(heard) & set(spoken)) / len(set(heard))
    return overlap >= 0.6
