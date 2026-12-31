"""A bounded route follower for the Aktobe world, independent of language inference."""

import math
from core.classroom_map import FURNITURE, Grid, Rect, Place, chair_approach, in_room, landmarks, read_furniture, steering


class ClassroomDrive:
    def __init__(self, robot):
        self.robot = robot
        self.lidar = robot.getDevice("aisle lidar")
        self.lidar.enable(64)
        self.nodes = {}
        self.map_valid = False
        self.rects = {}
        self.places = {}
        self.route = []
        self.key = None
        self.clearance_deadline = None
        self.refresh()

    def refresh(self):
        if not self.map_valid:
            # Reacquire node handles only on the next observation. Never
            # silently continue the current trip after losing a reading.
            self.nodes = {k: self.robot.getFromDef(v[0]) for k, v in FURNITURE.items()}
        rects = read_furniture(self.nodes)
        self.map_valid = rects.keys() == FURNITURE.keys()
        if not self.map_valid:
            return False
        if rects == self.rects:
            return False
        self.rects = rects
        self.places = landmarks(rects)
        if self.key == "origin":
            self.places["origin"] = self.departure
        return True

    def cancel(self):
        self.route.clear()
        self.places.pop("origin", None)
        self.departure = None
        self.clearance_deadline = None
        self.key = None

    def start(self, c, key, *, face_only=False, departure=None, obstacles=()):
        self.refresh()
        self.cancel()
        if not self.map_valid:
            c.tracks(0, 0)
            return False
        if key == "origin":
            if departure is None:
                return False
            self.departure = self.places[key] = departure
        self.key = key
        self.face_only = face_only
        self.extra = list(obstacles)
        self.started = self.checked = self.progress_at = c.robot.getTime()
        self.best = math.inf
        self.replans = 0
        self.last_replan = ""
        self.settled = 0
        self.last_scan = -1.0
        self.last_return = None
        return self.plan(c, tuple(c.gps.getValues()[:2]))

    def plan(self, c, xy):
        c.tracks(0, 0)
        self.route = []
        self.straight_finish = False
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
            place = self.places[self.key]
            if self.key == "origin":
                # A skid-steer pivot at the goal can displace the chassis.
                # Prefer a short straight final approach in the saved heading.
                # A changed assignment can start midway through a turn. If the
                # long lead-in crosses furniture, try a shorter clear segment.
                # After a displaced pivot, do not pivot again on top of the goal.
                if math.dist(xy, place.stand) > .055:
                    for lead in (.95, .70, .50, .35):
                        approach = tuple(s - lead * (f - s) for s, f in zip(place.stand, place.face))
                        if not grid.clear(approach, place.stand):
                            continue
                        path = grid.route(xy, approach)
                        if path:
                            self.straight_finish = True
                            self.route = [*path, place.stand]
                            break
            if not self.route:
                self.route = grid.route(xy, place.stand)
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

    def reroute(self, c, xy, *, map_change=False, reason="I needed to correct my final approach."):
        self.last_replan = "The furniture map changed." if map_change else reason
        self.replans += 1
        if self.replans > 6:
            return "blocked"
        if not self.plan(c, xy):
            return "map_blocked" if map_change else "blocked"
        if self.replans == 1:
            c.say("The path changed. I'm taking another route.")
        return "running"

    def confirm_arrival(self, c, xy, error):
        """Recheck the target after settling, even between regular map polls."""
        place = self.places[self.key]
        target = self.rects.get(self.key)
        changed = self.refresh()
        if not self.map_valid:
            return "sensor_fault"
        if changed:
            if target != self.rects.get(self.key):
                return self.reroute(c, xy, map_change=True)
            # Rebuilding the landmarks drops a chair's sampled parking pose.
            if self.key.startswith("chair_"):
                self.places[self.key] = place
        # A skid-steer turn can move the axle after the final waypoint has
        # already been consumed. A pure turn has no translation objective.
        drift = math.dist(xy, place.stand)
        tolerance = 0.055 if self.key == "origin" else 0.12
        if not self.face_only and drift > tolerance:
            return self.reroute(c, xy)
        c.log("classroom_route", "pose_verified", target_id=self.key,
              position_error_m=None if self.face_only else round(drift, 4),
              heading_error_rad=round(abs(error), 4))
        return "arrived"

    def wait_for_clearance(self, c):
        """Keep an authorised visit while a piece of mapped furniture is being moved."""
        c.tracks(0, 0)
        self.clearance_deadline = c.robot.getTime() + 4.0
        self.changed_while_waiting = False
        c.log("classroom_route", "waiting", target_id=self.key)
        c.say("The path is blocked. I'll wait a moment.")

    def check_clearance(self, c, now, xy, obstacle):
        c.tracks(0, 0)
        if now >= self.clearance_deadline:
            return "blocked"
        if now - self.checked < .25:
            return "running"
        self.checked = now
        changed = self.refresh()
        if not self.map_valid:
            return "sensor_fault"
        if changed:
            # Require a second identical map sample before trying to depart.
            self.changed_while_waiting = True
        elif self.changed_while_waiting and not obstacle:
            self.changed_while_waiting = False
            if self.plan(c, xy):
                self.clearance_deadline = None
                # Waiting stationary is not a stalled motor. The original
                # overall deadline and replan budget still apply.
                self.progress_at, self.best, self.settled = now, math.inf, 0
                c.target = self.places[self.key].face
                c.log("classroom_route", "reopened", target_id=self.key)
                c.say("The path is clear. I'll continue.")
        return "running"

    def look_bearing(self, xy, yaw):
        """Aim into the next bend without changing the actual steering target."""
        if (not self.key or not self.map_valid or self.clearance_deadline is not None
                or not all(math.isfinite(v) for v in (*xy, yaw))):
            return None
        place = self.places.get(self.key)
        if not place:
            return None
        # Follow the route for a short distance ahead. The chassis still
        # visits every vertex and uses the original obstacle and turn gates.
        x, y = xy
        left = .54
        for point in (*self.route, place.face):
            length = math.dist((x, y), point)
            if length < .001:
                continue
            part = min(1., left / length)
            x, y = x + (point[0]-x)*part, y + (point[1]-y)*part
            left -= part * length
            if left < .001:
                break
        if not all(map(math.isfinite, (x, y))) or math.dist((x, y), xy) < .04:
            return None
        delta = math.atan2(y-xy[1], x-xy[0]) - yaw
        return math.atan2(math.sin(delta), math.cos(delta))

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
        if self.clearance_deadline is not None:
            return self.check_clearance(c, now, xy, check.status == "obstacle")
        if now - self.checked >= 0.25:
            self.checked = now
            target = self.rects.get(self.key)
            approach = self.places[self.key]
            changed = self.refresh()
            if not self.map_valid:
                c.tracks(0, 0)
                return "sensor_fault"
            if changed:
                # Preserve an unchanged seat's sampled approach when the map is rebuilt.
                if target != self.rects.get(self.key):
                    return self.reroute(c, xy, map_change=True)
                if self.key.startswith("chair_"):
                    self.places[self.key] = approach
                if self.route:
                    grid = Grid([*self.rects.values(), *self.extra])
                    if any(not grid.clear(a, b) for a, b in zip([xy, *self.route], self.route)):
                        return self.reroute(c, xy, map_change=True)

        place = self.places[self.key]
        returning = self.key == "origin"
        while self.route:
            final = returning and len(self.route) == 1
            tolerance = 0.03 if final else 0.045
            if final and self.straight_finish:
                # On an oblique approach the GPS may pass just beside the goal.
                # Switching to point pursuit here would make the tracks orbit it.
                ahead = sum((s - p) * (f - s) for p, s, f in zip(xy, place.stand, place.face))
                if ahead <= .015:
                    if math.dist(xy, place.stand) >= .055:
                        return self.reroute(c, xy)
                    tolerance = .055
            if math.dist(xy, self.route[0]) >= tolerance:
                break
            self.route.pop(0)
            self.best = math.inf
            self.progress_at = now
        waypoint = self.route[0] if self.route else place.face
        if returning and not self.route:
            # Track the original heading independently of residual position error.
            waypoint = tuple(p + f - s for p, f, s in zip(xy, place.face, place.stand))
        aim = waypoint
        if self.straight_finish and len(self.route) == 1:
            # The forward axle is 13 cm ahead of GPS. Track its goal so that
            # small cross-track errors do not trigger a pivot over the GPS fix.
            aim = tuple(s + .13 * (f - s) for s, f in zip(place.stand, place.face))
        left, right, error = steering(xy, yaw, aim)
        c.target = waypoint
        if not self.route:
            if abs(error) < 0.045:
                c.tracks(0, 0)
                self.settled += 1
                return self.confirm_arrival(c, xy, error) if self.settled >= 4 else "running"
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
            if scan is None or len(scan) != 181 or any(math.isnan(v) or v < 0 for v in scan):
                c.tracks(0, 0)
                return "sensor_fault"
            hits = scan_obstacles(scan, xy, yaw, distance, [*self.rects.values(), *self.extra])
            if hits:
                c.tracks(0, 0)
                self.extra.extend(hits)
                c.log("classroom_lidar", "obstruction", cells=len(hits))
                return self.reroute(c, xy, reason="The lidar detected an obstruction ahead.")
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
            return self.reroute(c, xy, reason="The forward range sensor detected an obstacle.")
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
