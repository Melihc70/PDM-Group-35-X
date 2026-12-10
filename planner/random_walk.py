"""Random walk with MPC: drive to random waypoints until the target is close AND in line of sight,
then drive to the target. The MPC drives in both phases; this file only picks the goal for the MPC.

    RANDOM WALK : goal = a random waypoint. A waypoint is only used if
                  1. the robot circle fits there (clearance >= r_safe from obstacles and walls),
                  2. the straight line from the car to it is free for the robot circle,
                  3. the car can drive on WP_ROOM past it (so it never ends nose-first against a wall),
                  4. it is WP_DIST_MIN ... WP_DIST_MAX away, preferably in the direction the car is driving
                     (its heading, or the opposite when it reverses). Without this the car could shuttle
                     back and forth: drive forward to a waypoint, reverse to the next one, forward again...
                  New waypoint when the current one is reached, after WP_TIMEOUT, or when the car has
                  moved less than STUCK_DIST in STUCK_TIME. A stuck car first gets a waypoint straight ahead
                  or straight behind: the MPC is linearised around a standing car, and then it can only plan
                  (almost) straight lines, so a waypoint to the side keeps it stuck.
    TO TARGET   : goal = the target. Switch once  |p - target| <= switch_dist  AND  the target is in line of
                  sight: the straight line from the car to the target does not cross any obstacle, and is
                  also wide enough for the car (LOS_WIDE). Without the width check the car sometimes saw the
                  target through a gap it does not fit through, and stayed stuck there.
                  Fallback: if the car is stuck while driving to the target (moved < STUCK_DIST in STUCK_TIME),
                  it goes back to the random walk, and may switch again after SWITCH_HOLD.

Collision avoidance itself is done by the MPC (obstacle constraints in mpc.py). The waypoint checks
only make sure the MPC is never sent into or behind an obstacle, where it could get stuck.

Multi-robot: set_trails() gives the traveled paths of the other robots (multi_robot.py). Waypoints are
then also checked against those paths, exactly like obstacles (a waypoint behind a path the car may not
cross would leave the MPC stuck). The line of sight to the target ignores them: the target is seen
across a path, and after the switch the paths no longer apply.

No ROS imports here: the same file is used offline and in ROS2 (like mpc.py and goals.py).
"""
import numpy as np
from goals import clearance
from multi_robot import seg_dist

WP_DIST_MIN = 1.0           # waypoint at least this far from the car [m]
WP_DIST_MAX = 3.0           # and at most this far [m]
WP_FRONT = np.deg2rad(60)   # first try waypoints within +-60 deg of the driving direction (a car turns slowly)
WP_ROOM = 1.0               # free straight line needed beyond the waypoint [m]
WP_TOL = 0.3                # waypoint reached [m]
WP_TIMEOUT = 15.0           # [s] without reaching the waypoint -> pick a new one
STUCK_TIME = 3.0            # [s] window for the stuck check
STUCK_DIST = 0.1            # moved less than this [m] in STUCK_TIME -> stuck, pick a new waypoint
WP_TRIES = 200              # random candidates per pick
LOS_STEP = 0.05             # [m] spacing of the points checked along a line
LOS_WIDE = True             # line of sight must be wide enough for the car (False = a thin line is enough)
SWITCH_HOLD = 5.0           # [s] after a fallback from the target to the random walk, before switching again


def clearance_trails(pts, obstacles, bounds, trails=None):
    """goals.clearance, plus the distance to traveled-path capsules trails = (segments S x 2 x 2, radius)."""
    d = clearance(pts, obstacles, bounds)
    if trails is not None and len(trails[0]):
        segs, r = trails
        d_tr = np.maximum(seg_dist(np.atleast_2d(pts), segs[:, 0], segs[:, 1]).min(axis=1) - r, 0.0)
        d = np.minimum(d, d_tr)
    return d


def segment_clear(a, b, obstacles, bounds, needed, trails=None):
    """True if every point of the segment a -> b has clearance >= needed.
    Checked on points LOS_STEP apart. Clearance changes at most 1 m per m, and every point of the
    segment is at most LOS_STEP/2 from a checked point, so asking LOS_STEP/2 more makes it exact."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / LOS_STEP)), 1) + 1
    pts = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
    return bool(np.all(clearance_trails(pts, obstacles, bounds, trails) >= needed + LOS_STEP / 2))


def line_of_sight(a, b, obstacles, bounds):
    """True if the straight line a -> b does not cross any obstacle (the sensor can see b from a)."""
    return segment_clear(a, b, obstacles, bounds, 0.0)


class RandomWalk:
    """Picks the goal for the MPC. Call goal(x0, t) every control step.

    target      : target position B [x, y]
    obstacles   : obstacle dicts (json / goals.py format); use mpc.convex_obstacles() first so the
                  waypoints are checked against the same shapes the MPC avoids
    bounds      : world [x_min, x_max, y_min, y_max]
    r_safe      : robot circle radius + margin [m] (same value as given to solve_mpc)
    switch_dist : switch to the target when it is this close and in line of sight [m]
    seed        : random seed (same seed -> same walk, if the car moves the same)
    """

    def __init__(self, target, obstacles, bounds, r_safe, switch_dist, seed=None):
        self.target = np.asarray(target, dtype=float)
        self.obstacles, self.bounds = list(obstacles), bounds
        self.r_safe, self.switch_dist = r_safe, switch_dist
        self.rng = np.random.default_rng(seed)
        self.mode = 'random_walk'
        self.waypoint = None
        self.t_waypoint = None           # time the current waypoint was picked
        self.n_waypoints = 0             # waypoints picked so far
        self.n_timeouts = 0              # waypoints given up (timeout or stuck)
        self.history = []                # (t, position) of the last STUCK_TIME seconds
        self.t_switch = None             # time of the (last) switch to the target
        self.n_fallbacks = 0             # times the car was stuck on the way to the target and walked again
        self.t_fallback = -np.inf        # time of the last fallback
        self.trails = None               # traveled paths of other robots: (segments S x 2 x 2, radius), see set_trails

    def set_trails(self, segments, radius):
        """Traveled paths the car may not cross (multi_robot.py). The waypoint is dropped if it is no longer free."""
        self.trails = (np.asarray(segments, dtype=float).reshape(-1, 2, 2), float(radius))
        if self.waypoint is not None and self.clear(self.waypoint)[0] < self.r_safe:
            self.waypoint = None

    def clear(self, pts):
        """Clearance from obstacles, walls and traveled paths."""
        return clearance_trails(pts, self.obstacles, self.bounds, self.trails)

    def crosses_trail(self, a, b):
        """True if the straight line a -> b touches a traveled path (its capsule)."""
        if self.trails is None or not len(self.trails[0]):
            return False
        return not segment_clear(a, b, [], [-np.inf, np.inf, -np.inf, np.inf], 0.0, self.trails)

    def seg_clear(self, a, b, needed):
        return segment_clear(a, b, self.obstacles, self.bounds, needed, self.trails)

    def set_obstacles(self, obstacles):
        """New obstacle list (e.g. from /obstacles). The current waypoint is dropped if it is no longer free."""
        self.obstacles = list(obstacles)
        if self.waypoint is not None and self.clear(self.waypoint)[0] < self.r_safe:
            self.waypoint = None

    def goal(self, x0, t):
        """Goal [x, y] for the MPC at state x0 = [x, y, theta] and time t [s]."""
        p = np.asarray(x0[:2], dtype=float)
        self.history = [(tk, pk) for tk, pk in self.history if t - tk <= STUCK_TIME] + [(t, p)]
        stuck = (t - self.history[0][0] >= STUCK_TIME - 1e-9
                 and max(np.linalg.norm(pk - p) for _, pk in self.history) < STUCK_DIST)

        if self.mode == 'to_target':
            if not stuck:
                return self.target
            self.mode, self.waypoint = 'random_walk', None              # stuck on the way: walk again
            self.n_fallbacks += 1
            self.t_fallback = t
            self.history = [(t, p)]

        if (t - self.t_fallback >= SWITCH_HOLD
                and np.linalg.norm(self.target - p) <= self.switch_dist and self.in_sight(p)):
            self.mode, self.t_switch = 'to_target', t                  # close and visible: switch
            self.history = [(t, p)]
            return self.target

        if self.waypoint is not None and np.linalg.norm(self.waypoint - p) < WP_TOL:
            self.waypoint = None                                        # reached
        if self.waypoint is not None and (t - self.t_waypoint > WP_TIMEOUT or stuck):
            self.waypoint = None                                        # give up, try another direction
            self.n_timeouts += 1
            self.history = [(t, p)]                                     # give the new waypoint STUCK_TIME
        if self.waypoint is None:
            self.waypoint = self.pick_straight(x0) if stuck else None
            if self.waypoint is None:
                self.waypoint = self.pick(x0)
            self.t_waypoint = t
            self.n_waypoints += 1
        return self.waypoint

    def in_sight(self, p):
        """Line of sight from p to the target (see the top). With LOS_WIDE the line must keep r_safe free,
        but never more than the car and the target themselves have (e.g. a target close to a wall)."""
        if not LOS_WIDE:
            return line_of_sight(p, self.target, self.obstacles, self.bounds)
        c = clearance(np.array([p, self.target]), self.obstacles, self.bounds)
        needed = max(min(self.r_safe, c[0] - LOS_STEP, c[1] - LOS_STEP), 0.0)
        return segment_clear(p, self.target, self.obstacles, self.bounds, needed)

    def pick_straight(self, x0):
        """Waypoint straight ahead or straight behind the car (random order), the farthest free one
        between WP_DIST_MIN and WP_DIST_MAX. None if both directions are blocked."""
        p, theta = np.asarray(x0[:2], dtype=float), x0[2]
        needed = min(self.r_safe, self.clear(p)[0] - LOS_STEP)
        for sign in self.rng.permutation([1.0, -1.0]):
            direction = sign * np.array([np.cos(theta), np.sin(theta)])
            for dist in np.linspace(WP_DIST_MAX, WP_DIST_MIN, 5):
                wp = p + dist * direction
                if (self.clear(wp)[0] >= self.r_safe
                        and self.seg_clear(p, wp, needed) and not self.crosses_trail(p, wp)):
                    return wp
        return None

    def pick(self, x0):
        """Random waypoint, see the checks at the top. First in the driving direction, then in any direction."""
        p, theta = np.asarray(x0[:2], dtype=float), x0[2]
        moved = p - self.history[0][1] if self.history else np.zeros(2)
        if np.linalg.norm(moved) > 0.3:                                 # driving direction of the last STUCK_TIME
            theta = np.arctan2(moved[1], moved[0])                      # (= heading + 180 deg when reversing)
        # The line must keep r_safe free, but if the car is already a bit closer than that (the soft
        # constraints allow a few cm), only ask that the line does not get closer than the car is now.
        needed = min(self.r_safe, self.clear(p)[0] - LOS_STEP)
        for k in range(WP_TRIES):
            spread = WP_FRONT if k < WP_TRIES // 2 else np.pi           # second half of the tries: any direction
            ang = theta + self.rng.uniform(-spread, spread)
            dist = self.rng.uniform(WP_DIST_MIN, WP_DIST_MAX)
            direction = np.array([np.cos(ang), np.sin(ang)])
            wp = p + dist * direction
            if (self.seg_clear(wp, wp + WP_ROOM * direction, self.r_safe)
                    and self.seg_clear(p, wp, needed) and not self.crosses_trail(p, wp)):
                return wp
        # No free straight line from here (e.g. the car is boxed in): any free point within reach,
        # the MPC finds its own way or the timeout picks again.
        # (Never across a traveled path of another robot, though: the MPC may not cross it.)
        for _ in range(WP_TRIES):
            ang = self.rng.uniform(-np.pi, np.pi)
            wp = p + self.rng.uniform(0.3, WP_DIST_MAX) * np.array([np.cos(ang), np.sin(ang)])
            if self.clear(wp)[0] >= self.r_safe and not self.crosses_trail(p, wp):
                return wp
        return p.copy()                                                 # nothing free at all: stay here
