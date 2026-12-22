"""A bounded route follower for the Aktobe world, independent of language inference."""

import math
from core.classroom_map import FURNITURE, Grid, Rect, Place, chair_approach, in_room, landmarks, read_furniture, steering


class ClassroomDrive:
    def __init__(self, robot):
        self.lidar = robot.getDevice("aisle lidar")
        self.lidar.enable(64)
        self.nodes = {k: robot.getFromDef(v[0]) for k, v in FURNITURE.items()}
        self.rects = {}
        self.places = {}
        self.route = []
        self.key = None
        self.refresh()

    def refresh(self):
        rects = read_furniture(self.nodes)
        if rects == self.rects:
            return False
        self.rects = rects
        self.places = landmarks(rects)
        return True

    def cancel(self):
        self.route.clear()
        self.key = None

    def start(self, c, key, *, face_only=False):
        self.refresh()
        self.cancel()
        self.key = key
        self.face_only = face_only
        self.extra = []
        self.started = self.checked = self.progress_at = c.robot.getTime()
        self.best = math.inf
        self.replans = 0
        self.settled = 0
        self.last_scan = -1.0
        self.last_return = None
        return self.plan(c, tuple(c.gps.getValues()[:2]))

    def plan(self, c, xy):
        c.tracks(0, 0)
        self.route = []
        if not all(math.isfinite(v) for v in xy):
            return False
        grid = None if self.face_only else Grid([*self.rects.values(), *self.extra])
        if self.key in self.rects and self.key.startswith("chair_"):
            seat = self.rects[self.key]
            if grid:
                self.route = chair_approach(grid, xy, seat)
            self.places[self.key] = Place(self.route[-1] if self.route else xy, (seat.x, seat.y))
        elif self.key not in self.places:
            return False
        elif grid:
            self.route = grid.route(xy, self.places[self.key].stand)
        self.best = math.inf
        self.progress_at = c.robot.getTime()
        self.settled = 0
        c.log(
            "classroom_route",
            "planned",
            target_id=self.key,
            waypoints=len(self.route),
            replans=self.replans,
        )
        return self.face_only or bool(self.route)

    def reroute(self, c, xy):
        self.replans += 1
        if self.replans > 6 or not self.plan(c, xy):
            return "blocked"
        if self.replans == 1:
            c.say("The path changed. I'm taking another route.")
        return "running"

    def step(self, c):
        now = c.robot.getTime()
        xy = tuple(c.gps.getValues()[:2])
        yaw = c.imu.getRollPitchYaw()[2]
        if c.mode != "floor" or c.emergency_stop:
            return "locked"
        if not all(math.isfinite(v) for v in (*xy, yaw)):
            return "sensor_fault"
        if now - self.started > 145 or now - self.progress_at > 12:
            return "timeout"
        reading = float("nan") if c.range_fault_injected else c.range_sensor.getValue()
        check = c.range_safety.evaluate(reading, max_range_m=1.5, stop_distance_m=0.50)
        if check.status in ("retry", "sensor_fault"):
            c.tracks(0, 0)
            return "running" if check.status == "retry" else "sensor_fault"
        if now - self.checked >= 0.25:
            self.checked = now
            if self.refresh():
                return self.reroute(c, xy)

        place = self.places[self.key]
        while self.route and math.dist(xy, self.route[0]) < 0.045:
            self.route.pop(0)
            self.best = math.inf
            self.progress_at = now
        waypoint = self.route[0] if self.route else place.face
        left, right, error = steering(xy, yaw, waypoint)
        c.target = waypoint
        if not self.route:
            if abs(error) < 0.045:
                c.tracks(0, 0)
                self.settled += 1
                return "arrived" if self.settled >= 4 else "running"
            self.settled = 0
            c.tracks(
                -math.copysign(max(0.45, abs(right - left) / 2), error),
                math.copysign(max(0.45, abs(right - left) / 2), error),
            )
            return "running"

        distance = math.dist(xy, waypoint)
        if left + right > 0 and now - self.last_scan >= 0.064:
            self.last_scan = now
            scan = self.lidar.getRangeImage()
            if len(scan) != 181 or any(math.isnan(v) for v in scan):
                return "sensor_fault"
            hits = scan_obstacles(scan, xy, yaw, distance, [*self.rects.values(), *self.extra])
            if hits:
                c.tracks(0, 0)
                self.extra.extend(hits)
                c.log("classroom_lidar", "obstruction", cells=len(hits))
                return self.reroute(c, xy)
        if distance < self.best - 0.025:
            self.best = distance
            self.progress_at = now
        if check.status == "obstacle" and left + right > 0:
            # Never drive into a sonar return. Mark unmodelled obstructions for this trip.
            c.tracks(0, 0)
            reach = 0.205 + check.distance_m
            obstacle = Rect(
                xy[0] + reach * math.cos(yaw), xy[1] + reach * math.sin(yaw), 0.09, 0.09
            )
            if self.last_return and self.last_return.near(obstacle.x, obstacle.y, 0.02):
                return "blocked"
            self.last_return = obstacle
            self.extra.append(obstacle)
            return self.reroute(c, xy)
        c.tracks(left, right)
        c.approach_motion_started = True
        return "running"


def scan_obstacles(scan, xy, yaw, distance, known):
    """Project unexpected returns in the swept lane into temporary 10 cm cells."""
    cells = set()
    for i in range(1, len(scan) - 1):
        depth = scan[i]
        if not 0.025 <= depth <= 1.75:
            continue
        # Reject isolated depth discontinuities along silhouette edges. The
        # independent forward sonar still stops for narrow obstructions.
        if any(abs(depth - scan[j]) > 0.09 for j in (i - 1, i + 1)):
            continue
        angle = math.radians(90 - i)
        forward = 0.215 + depth * math.cos(angle)
        lateral = depth * math.sin(angle)
        if forward > distance + 0.40 or abs(lateral) > 0.42:
            continue
        x = xy[0] + forward * math.cos(yaw) - lateral * math.sin(yaw)
        y = xy[1] + forward * math.sin(yaw) + lateral * math.cos(yaw)
        if in_room(x, y, 0.0) and not any(r.near(x, y, 0.07) for r in known):
            cells.add((round(x, 1), round(y, 1)))
    return [Rect(x, y, 0.059, 0.059) for x, y in sorted(cells)]
