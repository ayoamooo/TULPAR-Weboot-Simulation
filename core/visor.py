"""Live 384 x 252 Webots display. No bitmap frames or third-party renderer."""

import math

from core.face_animation import eye_pose


BACKGROUND = 0x010306
ICE = 0x94FAFF
TEAL = 0x26E3EE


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


def draw_visor(display, emotion, time_s, *, speaking=False, gaze=0.0):
    """Offset the eyes toward a visible target. Speech motion follows playback state."""
    display.setColor(BACKGROUND)
    display.fillRectangle(0, 0, 384, 252)
    pose = eye_pose(emotion, time_s)
    offset = round(14 * pose.pupil_x + 18 * max(-1.0, min(1.0, gaze)))
    y = 105 + round(19 * pose.pupil_y)
    for side, openness in ((-1, pose.left_open), (1, pose.right_open)):
        x = 192 + side * 81 + offset
        if emotion == "happy" or (emotion == "wink" and side == -1):
            _arc(display, x, y + 10, 35, round(-29 * openness), 11, ICE)
        elif emotion == "love" and openness > 0.2:
            display.setColor(0xFF729C)
            display.fillOval(x - 14, y - 9, 19, 19)
            display.fillOval(x + 14, y - 9, 19, 19)
            display.fillPolygon([x - 31, x + 31, x], [y, y, y + 34])
        else:
            radius = 39 if emotion == "surprised" else 32
            height = max(4, round(52 * openness))
            color = 0xFF9566 if emotion == "angry" else TEAL
            _pill(display, x, y, radius + 5, height + 5, 0x103646)
            _pill(display, x, y, radius, height, color)
            _pill(display, x, y - 2, radius - 4, max(2, height - 5), ICE)
            if height > 24:
                pupil_y = y + round(6 * pose.pupil_y)
                _pill(display, x, pupil_y, radius - 10, height - 12, 0x117B97)
                _pill(display, x, pupil_y - 4, radius - 12, height - 16, 0x072A42)
                display.setColor(0xFFFFFF)
                display.fillOval(x - 9, pupil_y - height + 24, 9, 9)
                display.setColor(ICE)
                display.fillOval(x + 10, pupil_y + 9, 4, 4)
        if emotion in ("sad", "angry"):
            direction = 1 if emotion == "angry" else -1
            display.setColor(0xFF9566 if emotion == "angry" else ICE)
            x1, x2 = x - 31 * side, x + 31 * side
            y1, y2 = 47 + direction * 12, 47 - direction * 12
            display.fillPolygon([x1, x2, x2, x1], [y1, y2, y2 + 9, y1 + 9])
        if emotion in ("happy", "love", "wink"):
            display.setColor(0xFF819A)
            display.fillOval(192 + side * 112, 157, 16, 6)

    if speaking:
        # A stylised activity indicator, without reading or storing speech samples.
        for i in range(-2, 3):
            amplitude = (1 + math.sin(15 * time_s + 1.6 * i)) / 2
            _pill(display, 192 + 15 * i, 181, 5, 6 + round((18 - abs(i) * 5) * amplitude), ICE)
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
        bend = {"sad": -14, "angry": -6, "sleepy": 0, "neutral": 10}.get(emotion, 21)
        _arc(display, 192, 175 if bend > 0 else 193, 31, bend, 6, ICE)
