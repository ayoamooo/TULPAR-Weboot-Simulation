"""Deterministic safety gate between spoken text, model intent and TULPAR actions."""

from dataclasses import dataclass
import re

from core.scene_targets import TARGET_ALIASES


# Only an immediate controller turn may unlock a pending or suspended action.
def is_affirmative(phrase):
    """Only a whole, unqualified acknowledgement can release a pending plan."""
    return bool(re.fullmatch(
        r"(?:yes|yeah|yep|sure|correct|that's right|confirm)|"
        r"(?:(?:yes|yeah|yep|sure|okay|ok) )?(?:please )?(?:go ahead|do it|please do)|"
        r"(?:yes|yeah|yep|sure) please",
        phrase,
    ))


RESUMPTIONS = frozenset((
    "resume", "continue", "continue the previous task", "continue what you were doing before",
    "finish the previous task", "resume the previous task", "carry on",
))


EMOTIONS = {
    "neutral", "happy", "sad", "surprised", "angry", "sleepy", "wink", "love", "thinking"
}
_WAKE_WORD_PREFIX = re.compile(
    r"^(?:(?:(?:hey|hi|hello|okay|ok|please)\s+)?t[ou]ll?\s?par|hey\s+robot)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CommandDecision:
    action: str
    emotion: str | None = None


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def strip_conversation_wake_word(text: str) -> str | None:
    """Return speech addressed to TULPAR, or None for ambient conversation."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    match = _WAKE_WORD_PREFIX.match(stripped)
    return stripped[match.end():].strip() if match else None


def speech_followup(text):
    """Short questions may interrupt. They never authorise a stored action."""
    body = strip_conversation_wake_word(text)
    phrase = normalise(re.sub(r"[^a-zA-Z0-9' ]", " ", text if body is None else body))
    phrase = re.sub(r"^(?:(?:can|could|would) you )?(?:please )?", "", phrase)
    phrase = phrase.removesuffix(" please")
    if re.fullmatch(r"(?:repeat(?: (?:that|it|your answer|your last answer))?|"
                    r"say (?:it|that) again|what did you (?:just )?say)", phrase):
        return "repeat"
    if re.fullmatch(r"(?:why|how|when|what|where|who)(?: (?:so|then|exactly|else))?|"
                    r"(?:explain|clarify|rephrase|simplify)(?: (?:it|that|more|again)){0,2}|"
                    r"(?:one more|another) (?:example|analogy)|tell me more", phrase):
        return "discuss"
    return None


def parse_spoken_command(text: str) -> CommandDecision:
    """Return an allowed action, or conversation when no declared command matches."""
    phrase = re.sub(r"[^a-z0-9\s'-]", " ", normalise(text))
    phrase = normalise(phrase)
    if phrase not in {"hello tulpar", "hi tulpar"}:
        addressed = strip_conversation_wake_word(phrase)
        if addressed is not None:
            phrase = addressed
    phrase = phrase.removesuffix(" please")
    # Safety controls are deliberately matched before general conversation and
    # before the local model. Avoid treating incidental phrases such as
    # "don't stop" as a command.
    if re.fullmatch(
        r"(?:please )?(?:(?:activate|engage|enable|turn on) )?emergency stop",
        phrase,
    ):
        return CommandDecision("emergency_on")
    if re.fullmatch(
        r"(?:please )?(?:clear|release|disengage|disable|turn off) emergency stop",
        phrase,
    ):
        return CommandDecision("emergency_off")
    # A leading stop cancels the entire utterance, including any trailing action.
    if re.fullmatch(r"(?:(?:no|wait|okay|please|just) )*(?:stop|halt|freeze|cancel|abort) "
                    r"(?:there|here|right there|right now|it|that|and .+|the task|the plan)", phrase):
        return CommandDecision("stop")
    if _is_stop_request(phrase) or phrase in {
        "don't move", "do not move", "please don't move", "please do not move",
        "stay still", "stay there", "stay put", "please stay there", "please stay put",
    }:
        return CommandDecision("stop")

    if _is_mode_request(phrase, "floor"):
        return CommandDecision("mode_floor")
    if _is_mode_request(phrase, "tabletop"):
        return CommandDecision("mode_tabletop")

    if _is_operator_approach_request(phrase):
        return CommandDecision("approach_operator")
    wave = re.fullmatch(r"(?:please )?wave (?:with )?(?:your )?(left|right)(?: (?:hand|arm))?", phrase)
    if wave:
        return CommandDecision("wave_" + wave.group(1), "happy")
    if phrase in {
        "say hello", "say hi", "hello tulpar", "hi tulpar", "tulpar say hello",
        "tulpar say hi", "wave", "wave hello", "give me a wave", "greet me",
    }:
        return CommandDecision("greet", "happy")
    if phrase in {"where are you going", "what are you doing", "what is your status",
                  "what mode are you in", "are you moving"}:
        return CommandDecision("status")
    if phrase in {"what can you see", "what do you see", "which objects can you see"}:
        return CommandDecision("visible_objects")
    if phrase in {"nod", "nod your head", "nod yes"}:
        return CommandDecision("nod")
    if phrase in {"shake your head", "shake your head no"}:
        return CommandDecision("shake")
    look = re.fullmatch(
        r"(?:please )?(?:look|turn your head|face) (?:to (?:the )?)?(left|right|up|down|forward)",
        phrase,
    )
    if look:
        return CommandDecision("look_" + look.group(1))
    emotion_match = re.fullmatch(
        r"(?:(?:can|could|would) you )?(?:please )?(?:show|look|act|be|make) "
        r"(?:me )?(?:a |an |your )?([a-z]+)(?: face| expression)?", phrase
    )
    if emotion_match and emotion_match.group(1) in EMOTIONS:
        return CommandDecision("emotion", emotion_match.group(1))
    return CommandDecision("conversation")


def _is_stop_request(phrase: str) -> bool:
    command = r"(?:stop|halt|freeze|cancel|abort)(?: now| moving| the robot| the tracks)?"
    return bool(re.fullmatch(
        rf"(?:please )?(?:tulpar )?{command}|"
        rf"(?:please )?(?:can you|could you|would you) (?:please )?{command}",
        phrase,
    ))


def _is_operator_approach_request(phrase: str) -> bool:
    return bool(re.fullmatch(
        r"(?:please )?(?:tulpar )?(?:come|move|drive|approach) "
        r"(?:over |closer )?(?:here|me|to me|toward me|towards me|(?:the )?(?:operator|person|human))|"
        r"(?:please )?(?:tulpar )?come closer",
        phrase,
    ) or re.fullmatch(
        r"(?:please )?(?:can you|could you|would you) (?:please )?"
        r"(?:come|move|drive|approach) (?:over |closer )?(?:here|me|to me|toward me|towards me|(?:the )?(?:operator|person|human))|"
        r"(?:please )?(?:can you|could you|would you) (?:please )?come closer",
        phrase,
    ))


def _is_mode_request(phrase: str, mode: str) -> bool:
    phrase = phrase.replace("table top", "tabletop")
    mode_phrase = rf"{mode}(?: mode)?"
    patterns = (
        rf"(?:please )?(?:switch|change|set|select|enter|activate|use) to {mode_phrase}",
        rf"(?:please )?change into {mode_phrase}",
        rf"(?:please )?(?:switch|change|set|select|put) (?:the robot )?(?:to )?{mode_phrase}",
    )
    return any(re.fullmatch(pattern, phrase) for pattern in patterns)


_MOVEMENT = re.compile(
    r"^(?:please )?(?:tulpar[, ]+)?"
    r"(?:(?:can|could|would|will) you (?:please )?|i (?:want|would like) you to )?"
    r"(?:(?:go|move|drive|walk|head|navigate)(?: over| up| closer)? "
    r"(?:to|toward|towards|near|up to|next to|in front of)"
    r"|approach|come(?: over)? to|get(?: closer)? to|take me(?: over)? to)\b"
)


def named_destination(text: str, *, clarifying: bool = False) -> str | None:
    """Accept one complete destination, never a substring of a conditional request."""
    phrase = normalise(text).strip(" ,.!?")
    phrase = re.sub(r"^(?:i mean |i meant |please )?(?:the |that |a )?", "", phrase)
    phrase = re.sub(r",? (?:please|now|instead|please now)$", "", phrase)
    if clarifying:
        colour = re.fullmatch(r"(yellow|purple|violet|gold|orange)(?: one)?", phrase)
        if colour:
            phrase = colour.group(1) + " marker"
    for target_id, aliases in TARGET_ALIASES.items():
        if phrase in aliases:
            return target_id
    return None


def explicit_navigation_target(text: str) -> str | None:
    phrase = normalise(text)
    request = _MOVEMENT.match(phrase)
    return named_destination(phrase[request.end():]) if request else None


def is_scene_navigation_request(text: str) -> bool:
    return _MOVEMENT.match(normalise(text)) is not None


def allow_action(decision: CommandDecision, mode: str, emergency_stop: bool) -> bool:
    """Apply the safety gate before commands reach the simulated actuators."""
    if decision.action in {"stop", "emergency_on", "emergency_off", "status"}:
        return True
    if emergency_stop:
        return False
    if decision.action in {"approach_operator", "approach_marker", "approach_object"}:
        return mode == "floor"
    return True
