"""Small, local speaking contours. Only this module may generate Webots speech tags."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Speech:
    text: str
    markup: str
    rates: tuple[float, ...]


# A break must have following whitespace. Keep decimals and apostrophes intact.
BOUNDARY = re.compile(r"(?<=[,;:.!?])\s+")
TAG = re.compile(r"<\s*/?\s*[a-zA-Z!?][^<>]*>")
MEASURE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(m/s|km/h|mm|cm|km|m|ms|kg|hz|°c|%)(?!\w)", re.I)
UNITS = {
    "m/s": "metre{plural} per second", "km/h": "kilometre{plural} per hour",
    "mm": "millimetre{plural}", "cm": "centimetre{plural}", "m": "metre{plural}",
    "km": "kilometre{plural}", "ms": "millisecond{plural}", "hz": "hertz",
    "kg": "kilogram{plural}", "°c": "degree{plural} Celsius", "%": "percent",
}


def _measure(match):
    number, unit = match.groups()
    form = "" if re.fullmatch(r"0*1(?:\.0+)?", number) else "s"
    return number + " " + UNITS[unit.lower()].format(plural=form)


def spoken_text(message):
    # A slide, transcription or model response is never interpreted as markup.
    text = TAG.sub(" ", message)
    text = text.replace("<", " less than ").replace(">", " greater than ").replace("&", " and ")
    text = "".join(c if c.isprintable() or c.isspace() else " " for c in text)
    text = MEASURE.sub(_measure, text)
    text = re.sub(r"(?<![\w.])[-−](?=\d)", "minus ", text)
    text = re.sub(r"\s*—\s*|\s+[–-]\s+", ", ", text)
    return " ".join(text.split())


def phrase(message, emotion="neutral", *, expressive=True):
    """One cancellable utterance. No volume adjustment, remote synthesis or extra audio."""
    text = spoken_text(message)
    if not expressive or len(text.split()) < 3:
        return Speech(text, text, ())
    parts = BOUNDARY.split(text)
    colour = {"happy": .8, "surprised": 1.2, "thinking": -.3, "sad": -1.,
              "sleepy": -1.2, "love": .55, "angry": -.65}.get(emotion, 0.)
    tagged, rates = [], []
    for i, part in enumerate(parts):
        # Give questions a slight lift and leave room to hear a quantity.
        pitch = colour
        if part.endswith("?"):
            pitch += .8
        elif part.endswith((",", ";", ":")):
            pitch += .35
        elif i and part.endswith("."):
            pitch -= .45
        rate = 1.02 if len(part.split()) > 9 else 1.
        if any(c.isdigit() for c in part):
            rate = .94
        elif emotion in ("thinking", "sad", "sleepy"):
            rate = .96
        if pitch or rate != 1.:
            tags = []
            if pitch:
                tags.append(f'pitch="{pitch:+.2f}st"')
            if rate != 1.:
                tags.append(f'rate="{rate:.2f}"')
            tagged.append(f'<prosody {" ".join(tags)}>{part}</prosody>')
        else:
            tagged.append(part)
        rates.extend([rate] * len(part.split()))
    return Speech(text, " ".join(tagged), tuple(rates))
