"""Named, vision-recognisable objects that the virtual robot may approach."""

import math


SCENE_TARGETS = {
    "target-A": {
        "def_name": "MARKER_A",
        "model": "target-A",
        "spoken_name": "yellow marker",
        "aliases": (
            "target a", "marker a", "marked target a", "gold marker",
            "gold target", "gold object", "orange marker", "orange target",
            "orange object", "yellow marker", "yellow target", "yellow object",
        ),
    },
    "target-B": {
        "def_name": "MARKER_B",
        "model": "target-B",
        "spoken_name": "purple marker",
        "aliases": (
            "target b", "marker b", "marked target b", "purple marker",
            "purple target", "purple object", "violet marker", "violet target",
            "violet object",
        ),
    },
    "scene-bench": {
        "def_name": "SCENE_BENCH",
        "model": "scene-bench",
        "spoken_name": "bench",
        "aliases": ("bench", "the bench", "seat", "the seat"),
    },
    "scene-plant": {
        "def_name": "SCENE_PLANT",
        "model": "scene-plant",
        "spoken_name": "potted plant",
        "aliases": (
            "plant", "the plant", "potted plant", "the potted plant",
            "flower pot", "the flower pot",
        ),
    },
}


LAB_TARGETS = frozenset(SCENE_TARGETS)
SCENE_TARGETS.update({
    "scene-screen": {
        "def_name": "CLASS_SCREEN", "model": "scene-screen", "spoken_name": "screen",
        "aliases": ("screen", "display", "lecture screen", "interactive screen"),
    },
    "scene-board": {
        "def_name": "CLASS_BOARD", "model": "scene-board", "spoken_name": "board",
        "aliases": ("board", "whiteboard", "blackboard", "white board", "teaching board"),
    },
    "scene-desk": {
        "def_name": "CLASS_DESK", "model": "scene-desk", "spoken_name": "teacher's desk",
        "aliases": ("desk", "teacher desk", "teachers desk", "teacher's desk", "lectern"),
    },
})
CLASSROOM_TARGETS = frozenset(SCENE_TARGETS) - LAB_TARGETS

TARGET_ALIASES = {
    target_id: target["aliases"] for target_id, target in SCENE_TARGETS.items()
}

# At the controller's limited in-place search speed, allow approximately one
# full camera sweep before telling the operator to reorient the robot.
TARGET_SEARCH_TIMEOUT_S = 10.0

# Planar half-extents of the simulated approach targets, in world X/Y. The
# controller keeps the front sonar outside both the target footprint and its
# own front overhang instead of steering to an object's centre.
APPROACH_HALF_EXTENTS_XY = {
    "target-A": (0.15, 0.15),
    "target-B": (0.15, 0.15),
    "scene-bench": (0.625, 0.225),
    "scene-plant": (0.23, 0.23),
    "scene-screen": (.33, 1.16),
    "scene-board": (.25, .67),
    "scene-desk": (.45, .92),
    "operator": (0.20, 0.20),
    "marker": (0.15, 0.15),
}


def approach_standoff_distance(
    target_id: str | None,
    position_xy: tuple[float, float],
    target_xy: tuple[float, float],
    *,
    sensor_offset_m: float = 0.205,
    sensor_stop_distance_m: float = 0.50,
    safety_margin_m: float = 0.10,
) -> float:
    """Compute a centre-to-centre stop distance that clears the target surface.

    The target's axis-aligned footprint is projected onto the approach vector.
    The additional front-sensor offset, sonar stopping threshold, and margin
    keep the chassis from needing to touch the target to finish an approach.
    """
    dx = target_xy[0] - position_xy[0]
    dy = target_xy[1] - position_xy[1]
    distance = math.hypot(dx, dy)
    if distance <= 1e-9:
        return sensor_stop_distance_m + sensor_offset_m + safety_margin_m
    half_x, half_y = APPROACH_HALF_EXTENTS_XY.get(target_id, (0.20, 0.20))
    projected_extent = abs(dx / distance) * half_x + abs(dy / distance) * half_y
    return projected_extent + sensor_offset_m + sensor_stop_distance_m + safety_margin_m


def target_prompt_lines() -> str:
    """Return stable target descriptions for a local dialogue system prompt."""
    return "; ".join(
        f'{target_id} is the {target["spoken_name"]} '
        f'(also called {", ".join(target["aliases"])})'
        for target_id, target in SCENE_TARGETS.items()
    )


def validate_scene_navigation(
    transcript: str,
    target_id: str,
    mode: str,
    emergency_stop: bool,
    visible_models,
    recognition_age_s: float | None,
    max_recognition_age_s: float = 1.25,
) -> str | None:
    """Return a rejection reason, or ``None`` when a proposed approach is safe to start."""
    target = SCENE_TARGETS.get(target_id)
    if target is None:
        return "unknown_target"
    if explicit_target := _spoken_target(transcript):
        if explicit_target != target_id:
            return "intent_target_mismatch"
    else:
        return "intent_not_explicit"
    if mode != "floor":
        return "rejected_tabletop"
    if emergency_stop:
        return "rejected_emergency_stop"
    if recognition_age_s is None or recognition_age_s > max_recognition_age_s:
        return "recognition_frame_stale"
    if target["model"] not in set(visible_models):
        return "target_not_visible"
    return None


def target_search_state(
    target_visible: bool,
    recognition_fresh: bool,
    mode: str,
    emergency_stop: bool,
    elapsed_s: float,
    timeout_s: float = TARGET_SEARCH_TIMEOUT_S,
) -> str:
    """Classify a bounded in-place search before any approach can begin."""
    if mode != "floor":
        return "rejected_tabletop"
    if emergency_stop:
        return "rejected_emergency_stop"
    if recognition_fresh and target_visible:
        return "found"
    if elapsed_s >= timeout_s:
        return "not_found"
    return "searching"


def _spoken_target(transcript: str) -> str | None:
    from core.command_policy import explicit_navigation_target

    return explicit_navigation_target(transcript)
