"""Connects our code to Gazebo, and logs per-run metrics.

Every DT seconds:  read the car state from /car/odom  ->  MPC decides (v, delta)
                   ->  send (v, omega) on /car/cmd_vel
The room (start, goal, obstacles) comes from scenarios.py, the same file the Gazebo world is generated from.
ROS parameters: scenario (default "stage1"), seed (default 0, only used for stage3 / stage4),
                compensate_delay (default true, see predict_state),
                mode (default "target"): "target" = MPC straight to the goal B (as before),
                     "random_walk" = search: MPC to random waypoints (random_walk.py) until B is within
                     switch_dist AND in line of sight, then MPC to B,
                switch_dist (default R_D), walk_seed (default -1 = use seed), t_max (default 300 s, random walk only),
                occlusion (default true): the detection disc does not see through obstacles (uptime grid),
                bounds (default: scenario['bounds'], else none): room walls [x_min, x_max, y_min, y_max].
Metrics: completion time, uptime, computation time, closest distance to an obstacle,
age of the state the MPC works from; in random walk mode also the time B was found (seen) and the waypoints.
The driven path is saved to ~/pdm_runs/<scenario>_gazebo.csv (<scenario>_rw_gazebo.csv in random walk mode).
"""
import math
import os
import time
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from model import step, L, DT
from mpc import initial_guess, refine_guess, solve_mpc, shift
from scenarios import STAGES, R, R_D, GOAL_TOL, point_polygon_distance
from random_walk import RandomWalk

# Uptime: a step is "uptime" if the car's detection disc (radius R_D) covers at least one new grid cell.
# Placeholder metric until the team decides the explored-space grid.
CELL = 0.5             # grid resolution [m]

# Stall detection: the one-side obstacle method can get stuck next to a box corner (plan: stand still now,
# drive next step, forever); experiments must count that as a failure instead of hanging.
# Only in "target" mode: the random walk handles getting stuck itself (new waypoint after 3 s, see
# random_walk.py), and its runs end at t_max instead.
STALL_TIME = 2.0       # look back this long ... [s]
STALL_DIST = 0.05      # ... if P stayed this close to where it is now, the run is STALLED [m]
STALL_TICKS = round(STALL_TIME / DT)    # = 20 control steps

# Standing-still guess: linearised at v = 0, steering has no effect on the heading (theta_dot = v/L tan(delta)),
# so the MPC can only plan straight lines. With the random walk the goal often lies to the side, so a
# standing-still guess is rebuilt (see on_timer).
STILL_V = 0.05         # guess with all |v| below this counts as standing still [m/s]


def polygon_points(ob):
    """Corners (K x 2) of one obstacle from scenarios.py, whatever form it has:
    an array / list of corners, a dict with the corners under a common key, a shapely Polygon,
    an object with .vertices / .points / .corners, or a convex polygon as half-planes (A, b) with A p <= b."""
    if isinstance(ob, dict):
        for key in ('points', 'vertices', 'corners', 'polygon', 'poly', 'verts'):
            if key in ob:
                return polygon_points(ob[key])
        if 'A' in ob and 'b' in ob:
            return polygon_points((ob['A'], ob['b']))
        raise ValueError(f'unknown obstacle dict, keys {list(ob)}')
    if hasattr(ob, 'exterior'):                                       # shapely Polygon
        return np.asarray(ob.exterior.coords, dtype=float)[:-1, :2]   # last corner repeats the first
    for attr in ('vertices', 'points', 'corners'):
        if hasattr(ob, attr):
            return polygon_points(getattr(ob, attr))
    if isinstance(ob, (tuple, list)) and len(ob) == 2:                # maybe half-planes (A, b)
        try:
            A, b = np.asarray(ob[0], dtype=float), np.asarray(ob[1], dtype=float).ravel()
        except (ValueError, TypeError):
            A = b = None
        if A is not None and A.ndim == 2 and A.shape[1] == 2 and len(b) == len(A) and len(A) >= 3:
            pts = []                                                  # corners = crossings of two edges inside all others
            for i in range(len(A)):
                for j in range(i + 1, len(A)):
                    M = A[[i, j]]
                    if abs(np.linalg.det(M)) > 1e-9:
                        q = np.linalg.solve(M, b[[i, j]])
                        if np.all(A @ q <= b + 1e-7):
                            pts.append(q)
            pts = np.unique(np.round(pts, 9), axis=0)
            c = pts.mean(axis=0)
            return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    pts = np.asarray(ob, dtype=float)
    if pts.ndim == 2 and pts.shape[0] == 2 and pts.shape[1] != 2:     # 2 x K instead of K x 2
        pts = pts.T
    return pts.reshape(-1, 2)


def bounds_of(scenario, param):
    """Room walls [x_min, x_max, y_min, y_max]: ROS parameter, else scenario['bounds'], else no walls
    (fine if the walls are obstacle polygons in scenarios.py: waypoints need a free straight line from the
    car, so they never end up behind a wall)."""
    if len(param) == 4:
        return [float(b) for b in param], 'parameter'
    if scenario.get('bounds') is not None:
        return [float(b) for b in scenario['bounds']], "scenario['bounds']"
    return [-math.inf, math.inf, -math.inf, math.inf], 'none: walls must be obstacles in scenarios.py'


class Controller(Node):
    def __init__(self):
        super().__init__('controller')

        # ---- room from scenarios.py ----
        name = self.declare_parameter('scenario', 'stage1').value
        seed = self.declare_parameter('seed', 0).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        self.mode = self.declare_parameter('mode', 'target').value
        switch_dist = self.declare_parameter('switch_dist', float(R_D)).value
        walk_seed = self.declare_parameter('walk_seed', -1).value
        self.t_max = self.declare_parameter('t_max', 300.0).value
        self.occlusion = self.declare_parameter('occlusion', True).value
        bounds_param = self.declare_parameter('bounds', [0.0]).value      # [0.0] = not set (ROS needs a typed default)
        if self.mode not in ('target', 'random_walk'):
            raise ValueError(f'mode must be "target" or "random_walk", not "{self.mode}"')
        if name in ('stage1', 'stage2'):
            scenario = STAGES[name]()
        else:
            scenario = STAGES[name](seed=seed)                    # stage3 / stage4: random room from the seed
        self.goal = np.array(scenario['goal'], dtype=float)
        self.obstacles = scenario['obstacles']

        # Same obstacles for random_walk.py / goals.py: there an obstacle is a dict, here a polygon
        try:
            polys = [polygon_points(p) for p in self.obstacles]
        except (ValueError, TypeError) as e:
            raise ValueError(f'cannot read the corners of obstacle {self.obstacles[0]!r} ({type(self.obstacles[0])}) '
                             f'from scenarios.py: {e}') from e
        self.obstacles_rw = [{'type': 'polygon', 'points': p.tolist()} for p in polys]
        self.bounds, source = bounds_of(scenario, bounds_param)
        self.edges = (np.array([[a, b] for poly in polys for a, b in zip(poly, np.roll(poly, -1, axis=0))])
                      if polys else np.zeros((0, 2, 2)))                 # all obstacle edges, for the uptime line of sight
        self.walk = None
        if self.mode == 'random_walk':
            # r_safe = R: the same distance the run is judged on (d_min >= R) is kept free around waypoints
            self.walk = RandomWalk(self.goal, self.obstacles_rw, self.bounds, R, switch_dist,
                                   seed=seed if walk_seed < 0 else walk_seed)
        self.get_logger().info(f"scenario {scenario['name']}: goal {scenario['goal']}, "
                               f"{len(self.obstacles)} obstacle(s), delay compensation {self.compensate}, "
                               f"mode {self.mode}, walls {np.round(self.bounds, 2).tolist()} ({source}), "
                               f"occlusion {self.occlusion}")

        self.state = None                                                 # (x, y, theta), unknown until the first message
        self.stamp = None                                                 # when Gazebo measured that state (sim time) [s]
        self.last_stamp = None                                            # stamp of the state used in the last control step
        self.x_bar = None                                                 # guess trajectory (warm start)
        self.u_bar = None
        self.u_sent = np.zeros(2)                                         # last command sent (v, delta)
        self.mpc_goal = self.goal                                         # goal the current guess was built for
        # LISTEN: call on_odom for every new state. Queue depth 1 = keep only the newest message:
        # when a solve takes longer than DT, odom messages pile up and the MPC would start from an old state.
        self.create_subscription(Odometry, '/car/odom', self.on_odom, 1)
        self.cmd_pub = self.create_publisher(Twist, '/car/cmd_vel', 10)   # TALK: channel to send commands on
        self.create_timer(DT, self.on_timer)                              # call on_timer every DT = 0.1 s

        # ---- metrics ----
        self.t_start = None          # time at A (first control step)
        self.ages = []               # per solve: age of the state = now - odom stamp [s]
        self.solve_times = []        # per solve: solve_mpc time [s]
        self.visited = set()         # grid cells already explored
        self.uptime_steps = 0        # control steps that explored new space
        self.d_min = math.inf        # closest distance from P to any obstacle so far [m]
        self.last_sign = 0           # sign of the last non-zero v sent (+1 forward, -1 reverse)
        self.direction_changes = 0   # how often v changed sign (forward <-> reverse)
        self.skipped = 0             # timer ticks skipped because no new state had arrived
        self.recent = []             # positions P of the last STALL_TICKS logged ticks (stall detection)
        self.n_failed = 0            # failed MPC solves
        self.t_found = None          # random walk: time since A when B was first within switch_dist and in sight [s]
        self.done = False

        # ---- driven path, one row per tick, saved outside the repo ----
        folder = os.path.expanduser('~/pdm_runs')
        os.makedirs(folder, exist_ok=True)
        tag = '_rw' if self.mode == 'random_walk' else ''
        self.csv = open(os.path.join(folder, f"{scenario['name']}{tag}_gazebo.csv"), 'w')
        self.csv.write('t,x,y,theta,v,delta,goal_x,goal_y\n')            # goal_x, goal_y: what the MPC drove to

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9    # sim time if use_sim_time:=true

    def on_odom(self, msg):
        """Store the latest state. Heading: quaternion -> angle theta."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.state = (p.x, p.y, theta)
        self.stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def send(self, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))      # omega = theta_dot from the bicycle model
        self.cmd_pub.publish(cmd)
        self.u_sent = np.array([v, delta], dtype=float)

    def predict_state(self, x0, age):
        """Computation delay compensation (not on the slides; source: Findeisen & Allgoewer,
        "Computational delay in nonlinear model predictive control", IFAC ADCHEM 2004, check before citing).
        The old command keeps driving the car while the MPC solves, so the measured x0 is already in the past
        when the new command arrives. Predict where the car will be then, with the model and the old command:
          delay = state age + expected solve time (= last solve time; DT/2 at the first tick), clipped to [0, DT]
        x0 itself is still used for the goal check, the clearance and the CSV."""
        expected_solve = self.solve_times[-1] if self.solve_times else DT / 2
        delay = float(np.clip(age + expected_solve, 0.0, DT))
        return step(x0, self.u_sent, dt=delay)

    def log_tick(self, x0, v, delta):
        """Metrics for one tick: clearance, direction change, uptime, CSV row."""
        for poly in self.obstacles:                      # collision check: closest distance, must stay >= R
            self.d_min = min(self.d_min, point_polygon_distance(x0[:2], poly))
        sign = int(np.sign(round(v, 3)))                 # round: ignore v of about 0
        if sign != 0:
            if self.last_sign != 0 and sign != self.last_sign:
                self.direction_changes += 1
            self.last_sign = sign
        self.update_uptime(x0[0], x0[1])
        t = self.now() - self.t_start                    # CSV: time since A, measured state, input sent, MPC goal
        g = self.mpc_goal
        self.csv.write(f'{t:.3f},{x0[0]:.4f},{x0[1]:.4f},{x0[2]:.4f},{v:.4f},{delta:.4f},{g[0]:.4f},{g[1]:.4f}\n')
        self.csv.flush()                                 # keep the file complete even after Ctrl+C
        self.recent = (self.recent + [x0[:2].copy()])[-STALL_TICKS:]

    def stalled(self, x0):
        """True if P stayed within STALL_DIST of its current position during the last STALL_TICKS ticks."""
        if len(self.recent) < STALL_TICKS:
            return False                                 # not enough history yet
        return max(np.linalg.norm(p - x0[:2]) for p in self.recent) < STALL_DIST

    def update_uptime(self, x, y):
        """New cells in the detection disc. With occlusion, a cell only counts if its center is in line of
        sight from the car (the sensor does not see through obstacles). Only cells not yet visited are checked."""
        r = int(R_D / CELL)
        ix, iy = int(x // CELL), int(y // CELL)
        new = {(ix + i, iy + j)
               for i in range(-r, r + 1) for j in range(-r, r + 1)
               if math.hypot(i, j) * CELL <= R_D} - self.visited
        if self.occlusion and new:
            new = list(new)
            centers = (np.array(new, dtype=float) + 0.5) * CELL
            new = {c for c, ok in zip(new, self.visible(np.array([x, y]), centers)) if ok}
        if new:
            self.uptime_steps += 1
            self.visited |= new

    def visible(self, p, pts):
        """Line of sight for many points at once: True where the straight line p -> pts[i] crosses no obstacle
        edge and pts[i] is inside the walls. Same idea as random_walk.line_of_sight, but exact (edge crossings
        instead of sampled points) and vectorised, because it runs for up to ~100 cells every tick."""
        b = self.bounds
        ok = (pts[:, 0] >= b[0]) & (pts[:, 0] <= b[1]) & (pts[:, 1] >= b[2]) & (pts[:, 1] <= b[3])
        if not len(self.edges):
            return ok
        a1, a2 = self.edges[:, 0], self.edges[:, 1]                  # obstacle edges a1 -> a2 (E x 2)

        def cross(o, u, w):                                          # z of (u - o) x (w - o), broadcast
            return (u[..., 0] - o[..., 0]) * (w[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (w[..., 0] - o[..., 0])
        q = pts[:, None, :]                                          # M x 1 x 2
        d1 = cross(a1[None], a2[None], p[None, None])                # which side of each edge is the car
        d2 = cross(a1[None], a2[None], q)                            # ... and each cell center
        d3 = cross(p[None, None], q, a1[None])                       # which side of each sight line are the edge ends
        d4 = cross(p[None, None], q, a2[None])
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)                          # proper crossing: M x E
        return ok & ~hit.any(axis=1)

    def report(self, result):
        """result: 'REACHED', 'STALLED' or 'TIMEOUT'."""
        t_complete = self.now() - self.t_start
        uptime = self.uptime_steps * DT
        total, n = sum(self.solve_times), len(self.solve_times)
        safe = 'OK' if self.d_min >= R else f'COLLISION RISK, < R = {R} m'
        walk = ''
        if self.walk is not None:
            found = f'{self.t_found:6.2f} s' if self.t_found is not None else 'never'
            walk = (f'target found (in range + line of sight): {found}\n'
                    f'waypoints               : {self.walk.n_waypoints} ({self.walk.n_timeouts} given up), '
                    f'{self.walk.n_fallbacks} fallback(s) from the target to the random walk\n')
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'result: {result}   (mode: {self.mode})\n'
            f'completion time (A -> B): {t_complete:6.2f} s\n'
            + walk +
            f'uptime                  : {uptime:6.2f} s  ({uptime / max(t_complete, 1e-9):.0%} of completion time)\n'
            f'explored cells          : {len(self.visited)} ({len(self.visited) * CELL ** 2:.1f} m2, '
            f'occlusion {self.occlusion})\n'
            f'cumulative computation  : {total:6.3f} s over {n} solves (mean {1e3 * total / max(n, 1):.1f} ms), '
            f'{self.n_failed} failed\n'
            f'closest distance to an obstacle: {self.d_min:.3f} m ({safe})\n'
            f'direction changes       : {self.direction_changes} (v changed sign {self.direction_changes} times)\n'
            f'skipped ticks (no new state): {self.skipped}\n'
            f'state age               : mean {1e3 * np.mean(self.ages or [0]):.0f} ms, '
            f'max {1e3 * np.max(self.ages or [0]):.0f} ms\n'
            f'solve time              : mean {1e3 * np.mean(self.solve_times or [0]):.0f} ms, '
            f'max {1e3 * np.max(self.solve_times or [0]):.0f} ms, '
            f'{sum(t > DT for t in self.solve_times)} of {n} ticks longer than DT\n'
            '======================')

    def finish(self, x0, result):
        """Stop the car, log the last tick and report."""
        self.send(0.0, 0.0)
        self.log_tick(x0, 0.0, 0.0)
        self.report(result)
        self.done = True

    def mpc_goal_now(self, x0):
        """Goal for the MPC: B in target mode, else what the random walk says (a waypoint or B)."""
        if self.walk is None:
            return self.goal
        mode_before = self.walk.mode
        goal = self.walk.goal(x0, self.now())
        if self.walk.mode != mode_before and self.walk.mode == 'to_target':
            if self.t_found is None:
                self.t_found = self.now() - self.t_start
            self.get_logger().info(f'TARGET FOUND: {np.linalg.norm(x0[:2] - self.goal):.2f} m away and in line '
                                   f'of sight, switching from random walk to the target')
        elif self.walk.mode != mode_before:
            self.get_logger().warn('stuck on the way to the target: back to the random walk')
        return np.asarray(goal, dtype=float)

    def on_timer(self):
        """One control step: read state -> goal check -> (random walk: pick goal) -> delay compensation
        -> solve -> send -> log."""
        if self.state is None or self.done:
            return                                       # no state from Gazebo yet, or finished
        # A solve longer than DT makes the timer fire twice in a row without new odom in between;
        # solving again on the same state would overwrite the first command at once. So skip this tick.
        if self.stamp == self.last_stamp:
            self.skipped += 1
            return
        self.last_stamp = self.stamp
        x0 = np.array(self.state)
        if self.t_start is None:                         # first step = the car is at A
            self.t_start = self.now()

        if np.linalg.norm(x0[:2] - self.goal) <= GOAL_TOL:   # reached B (in both modes)
            self.finish(x0, 'REACHED')
            return

        if self.walk is None and self.stalled(x0):       # target mode: not at B and has not moved for STALL_TIME
            self.get_logger().warn(f'STALLED: P moved less than {STALL_DIST} m in the last {STALL_TIME} s, stopping')
            self.finish(x0, 'STALLED')
            return

        if self.walk is not None and self.now() - self.t_start >= self.t_max:   # random walk: time limit
            self.get_logger().warn(f'TIMEOUT: B not reached within t_max = {self.t_max} s, stopping')
            self.finish(x0, 'TIMEOUT')
            return

        goal = self.mpc_goal_now(x0)                     # B, or a random waypoint
        if not np.array_equal(goal, self.mpc_goal):
            self.mpc_goal = goal
            if self.u_bar is not None and np.all(np.abs(self.u_bar[0]) < STILL_V):
                self.x_bar = None                        # new goal + standing-still guess: build a new guess

        if self.x_bar is None:                           # no guess yet: the car stands still (start, or after a failed solve)
            # This tick only builds and refines the first guess (~50-150 ms, once) and sends nothing.
            # Its time is not stored in solve_times (so delay compensation ignores it) and no tick is logged.
            # last_stamp = None: the next tick may solve on this same state without being skipped,
            # since no command was sent here that a second solve could overwrite.
            self.x_bar, self.u_bar = initial_guess(x0)
            self.x_bar, self.u_bar = refine_guess(x0, goal, self.x_bar, self.u_bar, self.obstacles)
            self.last_stamp = None
            return
        # odom gives theta in [-pi, pi], the guess is continuous: shift the guess by whole turns so it starts
        # at the same angle as the car. Otherwise a wrap from +pi to -pi looks like a 360 deg heading error
        # (the random walk turns the car a lot, so this happens much more often than in target mode).
        self.x_bar[2] += 2 * math.pi * round((x0[2] - self.x_bar[2, 0]) / (2 * math.pi))

        age = self.now() - self.stamp                    # how old is the state the MPC starts from?
        self.ages.append(age)
        x_plan = self.predict_state(x0, age) if self.compensate else x0

        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x_plan, goal, self.x_bar, self.u_bar, self.obstacles)
        self.solve_times.append(time.perf_counter() - t0)

        if u_opt is None:
            self.n_failed += 1
            self.get_logger().warn('MPC failed, stopping and resetting the guess')
            self.send(0.0, 0.0)
            self.log_tick(x0, 0.0, 0.0)
            self.x_bar = None
            return

        v, delta = u_opt[0, 0], u_opt[1, 0]              # apply only the first input (receding horizon)
        self.send(v, delta)
        self.log_tick(x0, v, delta)
        self.x_bar, self.u_bar = shift(x_opt, u_opt)     # warm start for the next step


def main():
    rclpy.init()
    rclpy.spin(Controller())


if __name__ == '__main__':
    main()
