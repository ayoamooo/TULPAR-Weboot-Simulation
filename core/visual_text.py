"""Read text from a single virtual camera exposure. No source art or scene labels.

The optional OpenCV path looks for planar signs in the *target crop*, rectifies
perspective and compares OCR at different scales. All pixels stay in memory.
"""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
import math
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

from core.dialogue import check_turn_active


def panel_reader_available():
    return os.name == "nt" and find_spec("cv2") is not None and find_spec("numpy") is not None


def _communicate(child, data, timeout):
    # Writing an image to a Windows pipe can block while PowerShell starts.
    # Keep the controller's inference worker cancellable, even during that write.
    until = monotonic() + timeout
    with ThreadPoolExecutor(1, thread_name_prefix="tulpar-ocr") as pool:
        job = pool.submit(child.communicate, data)
        try:
            while True:
                check_turn_active()
                left = until - monotonic()
                if left <= 0:
                    return None
                try:
                    return job.result(timeout=min(.05, left))[0]
                except TimeoutError:
                    if job.done():
                        return job.result()[0]
        finally:
            if child.poll() is None:
                child.kill()


def read_lines(images, *, timeout=6.):
    """One bounded OS OCR invocation per observation, preserving empty results."""
    check_turn_active()
    if os.name != "nt" or not images or len(images) > 8:
        return ()
    data = b"\n".join(b64encode(image) for image in images)
    try:
        with subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
             str(Path(__file__).with_name("read_slide.ps1"))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as child:
            output = _communicate(child, data, timeout)
            if not output or child.returncode:
                return ()
    except (OSError, subprocess.SubprocessError):
        return ()
    check_turn_active()
    records = re.split(r"(?m)^---\r?$", output.decode("utf-8", errors="replace"))
    return tuple(s.strip() for s in records) if len(records) == len(images) else ()


def _candidates(image, cv, np):
    """Find centred quadrilaterals with a complete border in the target view."""
    h, w = image.shape[:2]
    grey = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    masks = [cv.Canny(grey, 27, 68)]
    masks.extend(cv.threshold(grey, level, 255, cv.THRESH_BINARY)[1]
                 for level in (72, 125, 171, 193, 205))
    outlines = []
    for mask in masks:
        contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        outlines.extend(c for c in contours if cv.contourArea(c) >= h*w*.006)
    seen = []
    for contour in sorted(outlines, key=cv.contourArea, reverse=True)[:120]:
        corners = cv.approxPolyDP(contour, .023 * cv.arcLength(contour, True), True)
        if len(corners) != 4 or not cv.isContourConvex(corners):
            continue
        x, y, width, height = cv.boundingRect(corners)
        if (min(x, y) < 1 or x+width >= w or y+height >= h or width < .2*w
                or abs((x + width/2)/w - .5) > .19 or height < 14):
            continue
        points = sorted(corners.reshape(4, 2).tolist(), key=lambda point: point[0])
        a, d = sorted(points[:2], key=lambda point: point[1])
        b, c = sorted(points[2:], key=lambda point: point[1])
        quad = np.float32([a, b, c, d])
        if any(np.linalg.norm(quad - prior) < .025 * max(h, w) for prior in seen):
            continue
        left, right = math.dist(a, d), math.dist(b, c)
        across = .5 * (math.dist(a, b) + math.dist(d, c))
        ratio = .5 * (left + right) / across
        if not (.055 < ratio < .95) or min(left, right) < 10:
            continue
        seen.append(quad)
        yield quad, ratio, min(left, right) / max(left, right)
        if len(seen) == 2:
            break


def _variants(image, panel, cv, np):
    quad, ratio, skew = panel

    def warp(width, correction):
        height = max(30, round(width * ratio * correction))
        rect = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
        matrix = cv.getPerspectiveTransform(quad, rect)
        patch = cv.warpPerspective(image, matrix, (width, height), flags=cv.INTER_CUBIC)
        grey = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        return 255 - grey if np.median(grey) < 160 else grey

    def sharpen(grey):
        return cv.addWeighted(grey, 1.7, cv.GaussianBlur(grey, (0, 0), 2.), -.7, 0)

    def contrast(grey):
        low, high = np.percentile(grey, [.6, 81])
        gain = 255 / max(15., high-low)
        return np.clip((sharpen(grey).astype(np.float32)-low)*gain, 0, 255).astype(np.uint8)

    # Strong foreshortening makes the short edge of a sign artificially tall
    # after rectification. Independent scales help keep the far end of a
    # label legible as the camera settles by a few pixels between visits.
    if skew < .56:
        for width, factor in ((420, .52), (480, .58), (360, .62)):
            yield contrast(warp(width, factor))
    elif ratio < .20:
        # Enlarging a narrow strip to slide size joins neighbouring strokes.
        # Keep one smooth view alongside two sharper, independently warped
        # views. All three preserve the measured aspect ratio.
        yield cv.normalize(warp(360, 1.), None, 0, 255, cv.NORM_MINMAX)
        for width in (420, 480):
            yield contrast(warp(width, 1.))
    else:
        yield contrast(warp(480, 1.))
        large = warp(820, 1.)
        yield cv.normalize(large, None, 0, 255, cv.NORM_MINMAX)
        high_pass = cv.addWeighted(large, 1.6, cv.GaussianBlur(large, (0, 0), 2.3), -.6, 0)
        yield cv.adaptiveThreshold(high_pass, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv.THRESH_BINARY, 31, 7)


def _panel_context(image, quad, cv, np):
    """Describe only measurable features of the particular panel that was read."""
    x, y, w, h = cv.boundingRect(quad)
    patch = image[y:y+h, x:x+w]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv.fillConvexPoly(mask, (quad - (x, y)).astype(np.int32), 255)
    if h >= 48:
        grey = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(grey, 6, 16, L2gradient=True)
        contours, _ = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
        near = cv.dilate(edges, np.ones((3, 3), np.uint8))
        for curve in sorted(contours, key=len, reverse=True)[:35]:
            if len(curve) < 48:
                continue
            ellipse = cv.fitEllipse(curve)
            (cx, cy), (a, b), _ = ellipse
            if not (max(18, .22*h) <= a <= b <= .93*h and a >= .72*b
                    and b/2 < cx < w-b/2 and a/2 < cy < h-a/2):
                continue
            ring = np.zeros_like(grey)
            cv.ellipse(ring, ellipse, 255, 1)
            points = ring > 0
            if points.any() and mask[points].all() and np.mean(near[points] > 0) >= .90:
                return "I can see a circle on the same panel."
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    hue, saturation, value = hsv[mask > 0].T
    bright = (saturation >= 65) & (value >= 64)
    for lo, hi, colour in ((92, 124, "blue"), (36, 83, "green"), (9, 20, "orange")):
        if np.mean(bright & (hue >= lo) & (hue <= hi)) > .72:
            return f"The panel is {colour}."
    # Look for separated bands of upright, differently coloured elements.
    lower = image[y+h:, x:x+w]
    if len(lower) >= 2*h and w >= 64:
        smooth = cv.medianBlur(lower, 5).astype(np.int16)
        diff = np.max(abs(smooth[:, 2:] - smooth[:, :-2]), axis=2) >= 35
        columns = (diff[:, 1:] & ~diff[:, :-1]).sum(axis=1) >= 5
        rows = np.flatnonzero(columns)
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
        bands = sum(len(group) >= max(6, w*.05) for group in groups)
        colours = cv.cvtColor(lower, cv.COLOR_BGR2HSV)
        saturated = (colours[:, :, 1] > 65) & (colours[:, :, 2] > 50)
        hist = np.bincount(colours[:, :, 0][saturated] // 30, minlength=6)
        if bands >= 2 and (hist > lower.shape[0] * w * .03).sum() >= 3:
            return "Below the sign I can see rows of different colours."
    return ""


def _strongest_line(lines):
    candidates = []
    for entry in lines.splitlines():
        height, _, raw = entry.partition(" ")
        text = " ".join(raw.split()).strip(" .")
        if (height.isdecimal() and int(height) >= 11 and 3 <= len(text) <= 75
                and re.fullmatch(r"[A-Za-z][a-zA-Z0-9 &'().,\-]*[a-zA-Z0-9)]", text)
                and re.search(r"[a-zA-Z]{3}", text) and not re.search(r"(.)\1{4,}", text)
                and not re.search(r"\b[A-Za-z]{3,}-[A-Za-z]\b", text)):
            candidates.append((int(height), text))
    return max(candidates, default=(0, ""), key=lambda row: row[0])[1]


def consensus(readings):
    """Keep only complete words corroborated across different transforms."""
    lines = [_strongest_line(s) for s in readings]
    matches = []
    partial = []
    for i, a in enumerate(lines):
        if not a:
            continue
        for b in lines[:i]:
            if not b:
                continue
            if a.casefold() == b.casefold():
                matches.append(min((a, b), key=str.isupper))
                continue
            # OCR sometimes breaks one word in two. Prefer the intact version.
            if a.casefold().replace(" ", "") == b.casefold().replace(" ", ""):
                matches.append(min((a, b), key=len))
                continue
            short, long = sorted((a, b), key=len)
            if len(short) >= 6 and long.casefold().startswith(short.casefold() + " "):
                partial.append(short)
    # Two complete readings outrank a third pass dropping the last word.
    matches = matches or partial
    if len({s.casefold() for s in matches}) > 1:
        return ""
    return matches[0] if matches else ""


@dataclass(frozen=True)
class Reading:
    text: str = ""
    blank: bool = False
    uncertain: bool = False
    context: str = ""

    def describe(self):
        if self.text:
            return f'The text reads “{self.text}”. {self.context}'.rstrip()
        if self.blank:
            return "There isn't enough detail in this view to read the image."
        return "I can't verify the wording from this angle. Could you give me a clearer view?"


def read_panel(frame):
    """Return an OCR observation, distinct from a spoken command or a model guess."""
    w, h, pixels = frame
    if not (64 <= w <= 1280 and 32 <= h <= 960 and len(pixels) == w*h*4):
        return Reading()
    if not panel_reader_available():
        return Reading()
    check_turn_active()
    try:
        import cv2 as cv
        import numpy as np
    except (ImportError, OSError):
        return Reading()
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 4)
    try:
        image = cv.cvtColor(image, cv.COLOR_BGRA2BGR)
        if np.max(np.ptp(image[::4, ::4], axis=(0, 1))) < 12:
            return Reading(blank=True)
        batches = []
        panels = []
        for panel in _candidates(image, cv, np):
            check_turn_active()
            panels.append(panel[0])
            for view in _variants(image, panel, cv, np):
                pad = 14 if view.shape[1] <= 480 else 11
                bordered = cv.copyMakeBorder(view, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=255)
                ok, png = cv.imencode(".png", bordered, [cv.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    return Reading()
                batches.append(png.tobytes())
    except (cv.error, ValueError):
        return Reading()
    lines = read_lines(batches)
    phrases = {text.casefold(): (text, panels[i//3]) for i in range(0, len(lines), 3)
               if (text := consensus(lines[i:i+3]))}
    if len(phrases) == 1:
        text, quad = next(iter(phrases.values()))
        check_turn_active()
        try:
            context = _panel_context(image, quad, cv, np)
        except (cv.error, ValueError):
            context = ""
        return Reading(text, context=context)
    # An unsuccessful read of a visible sign is different from finding no
    # sign. A raw full-frame retry could pick up text on an adjacent object.
    return Reading(uncertain=any(line.strip() for line in lines))
