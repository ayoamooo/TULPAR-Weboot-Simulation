"""Deterministic face animation timing for the robot visor."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EyePose:
    left_open: float
    right_open: float
    pupil_x: float
    pupil_y: float


def display_oval_from_bounds(x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert a top-left rectangle to Webots Display's centre-and-radii format."""
    return (x + width // 2, y + height // 2, max(1, width // 2), max(1, height // 2))


def _ease(t):
    t = min(1., max(0., t))
    return t * t * (3. - 2. * t)


def _blink(time_s):
    """Vary intervals without random frame state. The upper lid falls faster than it rises."""
    cycle = round((time_s - 3.98) / 4.6)
    centre = 3.98 + cycle * 4.6 + .81 * math.sin(2.38 * cycle)
    dt = time_s - centre
    return _ease((abs(dt) - .021) / (.083 if dt < 0 else .145))


def _fixation(time_s):
    """Brief shifts between stable points near the listener's face."""
    slot, delta = divmod(time_s, 2.13)
    t = _ease(delta / .14)
    def aim(index):
        return (.145 * math.sin(index * 2.55), .072 * math.sin(index * 1.18))
    return tuple(a + t * (b - a) for a, b in zip(aim(slot - 1), aim(slot)))


def eye_pose(emotion: str, time_s: float) -> EyePose:
    """Return eye openness and gaze offsets in a normalised range."""
    baseline = {
        "neutral": 0.92,
        "happy": 0.86,
        "sad": 0.70,
        "surprised": 1.0,
        "angry": 0.82,
        "sleepy": 0.38,
        "wink": 0.92,
        "love": 0.86,
        "thinking": 0.90,
    }.get(emotion, 0.92)
    blink = _blink(time_s)
    left_open = baseline * blink
    right_open = baseline * blink
    if emotion == "wink":
        wink_phase = (time_s + 0.4) % 2.8
        if wink_phase < 0.24:
            wink_open = abs((wink_phase / 0.24) * 2.0 - 1.0)
            left_open = 0.12 + 0.80 * wink_open
    gaze_x = 0.0
    gaze_y = 0.0
    if emotion == "thinking":
        gaze_x, gaze_y = 0.35, -0.32
    elif emotion == "sad":
        gaze_y = 0.28
    else:
        gaze_x, gaze_y = _fixation(time_s)
    return EyePose(left_open, right_open, gaze_x, gaze_y)


def mouth_curve_points(emotion: str, segments: int = 12) -> tuple[tuple[int, int], ...]:
    """Return points for a smile or frown using Display-compatible line segments."""
    if segments < 1:
        raise ValueError("segments must be positive")
    if emotion in ("happy", "love", "wink"):
        start, control, end = (80, 190), (128, 220), (176, 190)
    elif emotion == "sad":
        start, control, end = (80, 210), (128, 180), (176, 210)
    else:
        return ()

    points = []
    for index in range(segments + 1):
        t = index / segments
        inverse = 1.0 - t
        x = inverse * inverse * start[0] + 2 * inverse * t * control[0] + t * t * end[0]
        y = inverse * inverse * start[1] + 2 * inverse * t * control[1] + t * t * end[1]
        points.append((round(x), round(y)))
    return tuple(points)
