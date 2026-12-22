"""Live 384 x 252 Webots display. No bitmap frames or third-party renderer."""

import math
from enum import IntEnum

from core.face_animation import eye_pose


BACKGROUND = 0x03060A
ICE = 0xE4EEE7
AMBER = 0xF8AF50


class StatusLight(IntEnum):
    READY = 1
    THINKING = 2
    DRIVING = 3
    SPEAKING = 4
    LOCKED = 5


def status_light(*, locked, action, pending, speaking):
    """Give safety and travel priority over dialogue on the chest ring."""
    if locked:
        return StatusLight.LOCKED
    if action in ("approach", "search_target"):
        return StatusLight.DRIVING
    if pending:
        return StatusLight.THINKING
    if speaking:
        return StatusLight.SPEAKING
    return StatusLight.READY


def _arc(display, x, y, width, bend, weight, color):
    """A rounded stroke drawn in one filled polygon and two end caps."""
    samples = range(-10, 11)
    xs = [round(x + width * i / 10) for i in samples]
    ys = [round(y + bend * (1 - i * i / 100)) for i in samples]
    display.setColor(color)
    display.fillPolygon(xs + xs[::-1], [v - weight for v in ys] + [v + weight for v in reversed(ys)])
    for end in (xs[0], xs[-1]):
        display.fillOval(end, y, weight, weight)


def _pill(display, x, y, width, height, color):
    display.setColor(color)
    if height <= width:
        display.fillOval(x, y, width, max(2, height))
    else:
        offset = height - width
        display.fillRectangle(x - width, y - offset, 2 * width + 1, offset * 2)
        display.fillOval(x, y - offset, width, width)
        display.fillOval(x, y + offset, width, width)


def draw_visor(display, emotion, time_s, *, speaking=False, gaze=0.0, elevation=0.0, aperture=0.0):
    """Offset the eyes toward a visible target. Speech motion follows playback state."""
    display.setColor(BACKGROUND)
    display.fillRectangle(0, 0, 384, 252)
    pose = eye_pose(emotion, time_s)
    offset = round(14 * pose.pupil_x + 18 * max(-1.0, min(1.0, gaze)))
    y = 105 + round(19 * pose.pupil_y + 13 * max(-1., min(1., elevation)))
    for side, openness in ((-1, pose.left_open), (1, pose.right_open)):
        x = 192 + side * 76 + offset
        if emotion == "happy" or (emotion == "wink" and side == -1):
            _arc(display, x, y + 7, 27, round(-20 * openness), 8, ICE)
        elif emotion == "love" and openness > 0.2:
            display.setColor(AMBER)
            display.fillOval(x - 10, y - 6, 13, 13)
            display.fillOval(x + 10, y - 6, 13, 13)
            display.fillPolygon([x - 22, x + 22, x], [y, y, y + 24])
        else:
            radius = 28 if emotion == "surprised" else 20
            height = max(4, round((47 if emotion == "surprised" else 38) * openness))
            _pill(display, x, y, radius, height, AMBER if emotion == "angry" else ICE)
        if emotion in ("sad", "angry"):
            slope = (1 if emotion == "sad" else -1) * side
            display.setColor(ICE)
            display.fillPolygon([x-27, x+27, x+27, x-27],
                                [y-54-9*slope, y-54+9*slope, y-48+9*slope, y-48-9*slope])

    if speaking:
        # Three bars follow syllable timing estimated from the actual reply.
        for i in (-1, 0, 1):
            _pill(display, 192 + i * 17, 177, 5,
                  6 + round((15 - abs(i) * 7) * aperture), ICE)
    elif emotion == "surprised":
        display.setColor(ICE)
        display.fillOval(192, 184, 16, 20)
        display.setColor(BACKGROUND)
        display.fillOval(192, 184, 8, 12)
    elif emotion == "thinking":
        for i in range(3):
            size = 5 + round(3 * (1 + math.sin(6 * time_s - i * 1.8)))
            _pill(display, 168 + i * 24, 185, size, size, ICE)
    else:
        bend = {"sad": -14, "angry": -6, "sleepy": 0, "neutral": 4}.get(emotion, 21)
        _arc(display, 192, 175 if bend > 0 else 193, 30, bend, 6, ICE)
