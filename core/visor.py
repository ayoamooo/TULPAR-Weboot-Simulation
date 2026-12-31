"""Live 384 x 252 Webots display. No bitmap frames or third-party renderer."""

import math
from enum import IntEnum

from core.face_animation import eye_pose


BACKGROUND = 0x03060A
ICE = 0xE7FAF6
AMBER = 0xFFB851
IRIS = 0x298D90
EDGE = 0x8DD6CE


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


def _eye(display, x, y, openness, emotion, dx, dy):
    """Keep the moving pupil inside both eyelids, even at full gaze."""
    radius = 38 if emotion == "surprised" else 33
    height = max(4, round((50 if emotion == "surprised" else 46) * openness))
    tint = AMBER if emotion == "angry" else ICE
    if height < 12:
        _arc(display, x, y, radius - 3, 2, max(3, height // 2), tint)
        return
    _pill(display, x, y, radius + 2, height + 2, 0x814F24 if tint == AMBER else EDGE)
    _pill(display, x, y - 1, radius, height - 1, tint)
    iris_height = min(height - 6, 22 if emotion == "surprised" else 32)
    iris_width = 17 if emotion == "surprised" else 23
    # Limit tangential travel near a closing lid and in diagonal gaze.
    scale = max(1., math.hypot(dx, dy))
    u = x + round(min(9, radius - iris_width - 2) * dx / scale)
    v = y + round(min(8, height - iris_height - 4) * dy / scale)
    _pill(display, u, v, iris_width, iris_height, IRIS if tint == ICE else 0x8F4E23)
    _pill(display, u, v - 2, iris_width - 4, max(3, iris_height - 5), 0x06151C)
    if iris_height > 14:
        display.setColor(0xFFFFFF)
        display.fillOval(u - 8, v - iris_height + 12, 6, 6)
        display.setColor(EDGE)
        display.fillOval(u + 7, v + iris_height // 3, 3, 3)


def _speech_mouth(display, emotion, aperture):
    """Open the existing expression with the outgoing vowel envelope."""
    amount = min(1., max(0., aperture)) if math.isfinite(aperture) else 0.
    bend = {"happy": 14, "love": 13, "sad": -9, "angry": -5, "sleepy": 0}.get(emotion, 6)
    width = round(32 - 11 * amount + .15 * bend)
    y = 182 - bend // 2
    # Both lips follow the expression. Taper them into shared rounded
    # corners rather than overlaying an oval on a second mouth.
    gap = round(16 * amount)
    curve = round(bend * (1 - .72 * amount))
    xs, top, bottom = [], [], []
    for i in range(-14, 15):
        t = i / 14
        centre = y + curve * (1 - t*t)
        lift = gap * math.sqrt(max(0., 1 - t*t))
        xs.append(round(192 + t * width))
        top.append(round(centre - .68 * lift))
        bottom.append(round(centre + 1.1 * lift))
    display.setColor(ICE)
    display.fillPolygon(xs + xs[::-1], [u - 5 for u in top] + [v + 5 for v in reversed(bottom)])
    for end in (xs[0], xs[-1]):
        display.fillOval(end, y, 5, 5)
    if gap >= 2:
        display.setColor(BACKGROUND)
        display.fillPolygon(xs + xs[::-1], top + bottom[::-1])


def draw_visor(display, emotion, time_s, *, speaking=False, gaze=0.0, elevation=0.0,
               aperture=0.0, attention=0.0):
    """Offset the eyes toward a visible target. Speech motion follows playback state."""
    display.setColor(BACKGROUND)
    display.fillRectangle(0, 0, 384, 252)
    pose = eye_pose(emotion, time_s)
    focus = min(1., max(0., attention)) if emotion in ("neutral", "happy") else 0.
    drift = 1. - min(1., max(focus, math.hypot(gaze, elevation) * 3))
    dx = max(-1., min(1., pose.pupil_x * drift + gaze))
    dy = max(-1., min(1., pose.pupil_y * drift + elevation - .14 * focus))
    offset = round(13 * dx)
    centre = 101 + round(11 * dy)
    for side, openness in ((-1, pose.left_open), (1, pose.right_open)):
        x = 192 + side * 78 + offset
        y = centre + round(side * (2 * focus + (4 if emotion == "thinking" else 0)))
        openness = min(1., openness * (1. + .08 * focus))
        if (emotion == "happy" and not speaking and focus < .2) or (emotion == "wink" and side == -1):
            _arc(display, x, y + 10, 29, round(-23 * openness), 8, ICE)
        elif emotion == "love" and openness > 0.2:
            display.setColor(AMBER)
            display.fillOval(x - 10, y - 6, 13, 13)
            display.fillOval(x + 10, y - 6, 13, 13)
            display.fillPolygon([x - 22, x + 22, x], [y, y, y + 24])
        else:
            _eye(display, x, y, openness, emotion, dx, dy)
        if (focus > .25 or emotion == "thinking") and side == -1:
            lift = 1. if emotion == "thinking" else focus
            _arc(display, x, y - 53, round(20 * lift), round(-7 * lift), max(1, round(4 * lift)), ICE)
        if emotion in ("sad", "angry"):
            slope = (1 if emotion == "sad" else -1) * side
            display.setColor(ICE)
            display.fillPolygon([x-27, x+27, x+27, x-27],
                                [y-54-9*slope, y-54+9*slope, y-48+9*slope, y-48-9*slope])

    if speaking:
        _speech_mouth(display, emotion, aperture)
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
        bend = {"sad": -14, "angry": -6, "sleepy": 0, "neutral": 9}.get(emotion, 21)
        _arc(display, 192, 174 if bend > 0 else 193, 31, bend, 6, ICE)
