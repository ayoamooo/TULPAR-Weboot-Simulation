"""Checks for speech-only model turns. No action dispatch or persistent state."""
from difflib import SequenceMatcher
import re


def spoken_words(text):
    return re.findall(r"[a-z0-9']+", text.casefold().replace("’", "'"))


def recycled_answer(previous, candidate):
    """Ignore case, punctuation and cosmetic edits to a lengthy explanation."""
    left, right = spoken_words(previous), spoken_words(candidate)
    if not left or not right:
        return False
    if left == right:
        return True
    if min(len(left), len(right)) < 9:
        return False
    # Substantial new material is allowed, even if the opening repeats a term.
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= .91


def reports_unverified_action(text):
    """Locomotion completion and motor intents belong to the controller."""
    words = " ".join(spoken_words(text))
    return bool(re.search(
        r"\b(?:i|we)(?:'ve| have)? (?:just |already |successfully )?"
        r"(?:arrived|reached|drove|turned|nodded|waved|navigated|parked|moved|returned)\b|"
        r"\b(?:i|we)(?:'ll| will| am going to| are going to) (?:now )?"
        r"(?:drive|go|move|navigate|turn|head|approach|wave|nod|park|return)\b|"
        r"\b(?:i'm|i am|we're|we are) (?:now )?(?:driving|heading|moving|turning|navigating|"
        r"parked|approaching|waving|nodding|on my way)\b", words))


def spoken_form(text):
    """Drop presentation markup without discarding measurements or negation."""
    text = " ".join(text.split())
    text = re.sub(r"[*]{2}(.+?)[*]{2}|__([^_]+)__", lambda m: m[1] or m[2], text)
    text = re.sub(r"^#{1,6}\s+", "", text)
    return text.strip()
