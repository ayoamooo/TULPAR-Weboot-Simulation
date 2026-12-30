"""Resolve temporal dependencies between whole, independently understood clauses."""
import re

from core.classroom_plan import NEGATIVE, REQUEST, clean, single


RELATION = re.compile(r"\b(?:before|after|once)\b(?! (?:that|this)\b)")
ORDERED = re.compile(r"\s*(?:,|;|\b(?:and then|and|then|after that|followed by)\b)\s*")


def _clause(raw, previous, returning):
    # Give the existing skill grammar the complete complement. Inflection is
    # reversible only when exactly one base form yields a known, complete skill.
    body = REQUEST.sub("", clean(raw)).removeprefix("you ").removesuffix(" please")
    if returning.fullmatch(body):
        return "return_origin"
    verb, _, rest = body.partition(" ")
    variants = [verb]
    if verb.endswith("ing") and len(verb) > 4:
        base = verb[:-3]
        variants.extend((base, base + "e"))
        if base[-1:] == base[-2:-1]:
            variants.append(base[:-1])
    options = {single((v + " " + rest).strip(), previous) for v in variants}
    options.discard(None)
    return next(iter(options)) if len(options) == 1 else None


def _ordered(parts, returning, labels):
    previous = None
    steps = []
    for part in parts:
        clauses = ORDERED.split(re.sub(r",\s*(?=(?:and|then)\b)", " ", part.strip()))
        if len(clauses) + len(steps) > 9:
            return None
        for clause in clauses:
            step = _clause(clause, previous, returning)
            if not step or step == "inspect":
                return None
            if step.startswith("go_"):
                previous = step[3:]
                if previous not in labels:
                    return None
            steps.append(step)
    visits = sum(step.startswith("go_") for step in steps)
    if (not 1 <= visits <= 4 or "return_origin" in steps[:-1]
            or len(steps) - (steps[-1] == "return_origin") > 8):
        return None
    return tuple(steps)


def temporal_steps(text, returning, labels):
    """Resolve one explicit dependency. Preserve clause order within each group.

    A prefix 'before A, B' means B then A. A suffix 'A before B' means A
    then B. When speech recognition drops the comma, accept only a unique
    full decomposition. Never infer travel from a bare landmark.
    """
    if len(text) > 500 or re.search(r'["“”‘]|(?:^|\s)\'', text):
        return None
    raw = re.sub(r"^(?:please|now|okay|actually)[, ]+", "", text.strip().lower())
    matches = list(RELATION.finditer(raw))
    if len(matches) != 1 or NEGATIVE.search(clean(text)) or re.search(r"\bor\b", clean(text)):
        return None
    marker = matches[0]
    left, right = raw[:marker.start()].strip(" ,"), raw[marker.end():].strip()
    prefix = not left
    if not right:
        return None
    if not prefix and marker[0] != "before" and ORDERED.search(right):
        # A following conjunction could bind either to the subordinate
        # clause or to the whole sentence. Do not pick a scope by chance.
        return None
    if not prefix:
        groups = [(left, right)]
    elif "," in right:
        groups = [tuple(right.split(",", 1))]
    else:
        words = right.split()
        if len(words) > 36:
            return None
        groups = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    swap = (marker[0] == "before") == prefix
    answers = {_ordered(pair[::-1] if swap else pair, returning, labels) for pair in groups}
    answers.discard(None)
    return next(iter(answers)) if len(answers) == 1 else None
