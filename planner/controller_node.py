"""Connects our code to Gazebo, and logs per-run metrics.

Every DT seconds:  read the car state from /car/odom  ->  MPC decides (v, delta)
                   ->  send (v, omega) on /car/cmd_vel
The room (start, goal, obstacles) comes from scenarios.py, the same file the Gazebo world is generated from.
Stages 1-3 (goal mode): drive to the fixed goal; the run ends REACHED, STALLED or TIMEOUT.
Stage 4 (search mode): the target is hidden; the node runs the same frontier search as search_with_mpc in search.py
(grid, BFS legs to the nearest frontier, follow_point, room walls in the MPC); the run ends FOUND, NO FRONTIER,
STALLED or TIMEOUT.
ROS parameters: scenario (default "stage1"), seed (default 0, only used for stage3 / stage4),
                compensate_delay (default true, see predict_state).
Metrics: completion time, uptime, computation time, closest distance to an obstacle,
age of the state the MPC works from; in search mode also legs, driven length, explored % and closest distance to a wall.
The driven path is saved to ~/pdm_runs/<scenario>_gazebo.csv; in search mode also a plot ~/pdm_runs/<scenario>_gazebo.png.
"""
import math
import os
import time
import matplotlib
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from model import step, L, DT
from mpc import initial_guess, refine_guess, solve_mpc, shift
from scenarios import STAGES, R, R_D, GOAL_TOL, point_polygon_distance
from search import (make_grid, cell_of, mark_explored, frontier, nearest_frontier_path, follow_point,
                    wall_distance, plot_search, LOOKAHEAD, REACH, T_MAX)

matplotlib.use("Agg")

# Uptime: a step is "uptime" if the car's detection disc (radius R_D) covers at least one new grid cell.
# Placeholder metric until the team decides the explored-space grid.
CELL = 0.5             # grid resolution [m]

# Stall detection: the one-side obstacle method can get stuck next to a box corner (plan: stand still now,
# drive next step, forever); experiments must count that as a failure instead of hanging.
STALL_TIME = 2.0       # look back this long ... [s]
STALL_DIST = 0.05      # ... if P stayed this close to where it is now, the run is STALLED [m]
STALL_TICKS = round(STALL_TIME / DT)    # = 20 control steps


class Controller(Node):
    def __init__(self):
        super().__init__('controller')

        # ---- room from scenarios.py ----
        name = self.declare_parameter('scenario', 'stage1').value
        seed = self.declare_parameter('seed', 0).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        if name in ('stage1', 'stage2'):
            scenario = STAGES[name]()
        else:
            scenario = STAGES[name](seed=seed)                    # stage3 / stage4: random room from the seed
        self.scenario = scenario
        self.goal = np.array(scenario['goal'], dtype=float)
        self.obstacles = scenario['obstacles']
        self.search_mode = 'target' in scenario
        self.room = None
        if self.search_mode:
            self.target = np.array(scenario['target'], dtype=float)
            self.room = scenario['room']
            self.X, self.Y, self.free = make_grid(scenario)
            self.explored = np.zeros_like(self.free)
            self.start_frontier = None
            self.path = None
            self.legs = 0
        self.get_logger().info(f"scenario {scenario['name']}: goal {scenario['goal']}, "
                               f"{len(self.obstacles)} obstacle(s), delay compensation {self.compensate}")

        self.state = None                                                 # (x, y, theta), unknown until the first message
        self.stamp = None                                                 # when Gazebo measured that state (sim time) [s]
        self.last_stamp = None                                            # stamp of the state used in the last control step
        self.x_bar = None                                                 # guess trajectory (warm start)
        self.u_bar = None
        self.u_sent = np.zeros(2)                                         # last command sent (v, delta)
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
        self.positions = []
        self.wall_min = math.inf
        self.done = False

        # ---- driven path, one row per tick, saved outside the repo ----
        folder = os.path.expanduser('~/pdm_runs')
        os.makedirs(folder, exist_ok=True)
        self.csv = open(os.path.join(folder, f"{scenario['name']}_gazebo.csv"), 'w')
        self.csv.write('t,x,y,theta,v,delta\n')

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
        self.positions.append(x0[:2].copy())
        if self.room is not None:
            self.wall_min = min(self.wall_min, wall_distance(x0[:2], self.room))
        t = self.now() - self.t_start                    # CSV: time since A, measured state, input sent
        self.csv.write(f'{t:.3f},{x0[0]:.4f},{x0[1]:.4f},{x0[2]:.4f},{v:.4f},{delta:.4f}\n')
        self.csv.flush()                                 # keep the file complete even after Ctrl+C
        self.recent = (self.recent + [x0[:2].copy()])[-STALL_TICKS:]

    def stalled(self, x0):
        """True if P stayed within STALL_DIST of its current position during the last STALL_TICKS ticks."""
        if len(self.recent) < STALL_TICKS:
            return False                                 # not enough history yet
        return max(np.linalg.norm(p - x0[:2]) for p in self.recent) < STALL_DIST

    def update_uptime(self, x, y):
        r = int(R_D / CELL)
        ix, iy = int(x // CELL), int(y // CELL)
        new = {(ix + i, iy + j)
               for i in range(-r, r + 1) for j in range(-r, r + 1)
               if math.hypot(i, j) * CELL <= R_D} - self.visited
        if new:
            self.uptime_steps += 1
            self.visited |= new

    def report(self, result):
        """result: 'REACHED' / 'FOUND', 'STALLED', 'TIMEOUT' or 'NO FRONTIER'."""
        t_complete = self.now() - self.t_start
        uptime = self.uptime_steps * DT
        total, n = sum(self.solve_times), len(self.solve_times)
        safe = 'OK' if self.d_min >= R else f'COLLISION RISK, < R = {R} m'
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'result: {result}\n'
            f'completion time (A -> B): {t_complete:6.2f} s\n'
            f'uptime                  : {uptime:6.2f} s  ({uptime / t_complete:.0%} of completion time)\n'
            f'cumulative computation  : {total:6.3f} s over {n} solves (mean {1e3 * total / max(n, 1):.1f} ms)\n'
            f'closest distance to an obstacle: {self.d_min:.3f} m ({safe})\n'
            f'direction changes       : {self.direction_changes} (v changed sign {self.direction_changes} times)\n'
            f'skipped ticks (no new state): {self.skipped}\n'
            f'state age               : mean {1e3 * np.mean(self.ages):.0f} ms, max {1e3 * np.max(self.ages):.0f} ms\n'
            f'solve time              : mean {1e3 * np.mean(self.solve_times):.0f} ms, '
            f'max {1e3 * np.max(self.solve_times):.0f} ms, '
            f'{sum(t > DT for t in self.solve_times)} of {n} ticks longer than DT\n'
            + self.search_report() +
            '======================')

    def search_report(self):
        if not self.search_mode:
            return ''
        positions = np.array(self.positions)
        length = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
        explored_percent = 100 * (self.explored & self.free).sum() / self.free.sum()
        safe = 'OK' if self.wall_min >= R else f'COLLISION RISK, < R = {R} m'
        return (f'legs                    : {self.legs}\n'
                f'driven length           : {length:6.2f} m\n'
                f'explored                : {explored_percent:.0f} % of the free cells\n'
                f'closest distance to a wall: {self.wall_min:.3f} m ({safe})\n')

    def finish(self, x0, result):
        self.send(0.0, 0.0)
        self.log_tick(x0, 0.0, 0.0)
        self.report(result)
        self.done = True
        if self.search_mode:
            plot_search(self.scenario, self.X, self.Y, self.free, self.start_frontier, np.array(self.positions),
                        f"~/pdm_runs/{self.scenario['name']}_gazebo.png",
                        f"{self.scenario['name']} in Gazebo: {result}, explored area shaded")

    def search_goal(self, x0):
        p = x0[:2]
        if self.path is None or np.linalg.norm(p - self.path[-1]) <= REACH:
            cells = nearest_frontier_path(self.free, cell_of(p, self.scenario), frontier(self.free, self.explored))
            if cells is None:
                return None
            self.path = np.array([(self.X[cell], self.Y[cell]) for cell in cells])
            self.legs += 1
        return follow_point(self.path, p, LOOKAHEAD)

    def on_timer(self):
        """One control step: read state -> goal check -> delay compensation -> solve -> send -> log."""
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

        if self.search_mode:
            mark_explored(self.X, self.Y, self.explored, x0[:2])
            if self.start_frontier is None:
                self.start_frontier = frontier(self.free, self.explored)
            if np.linalg.norm(x0[:2] - self.target) <= R_D:
                self.finish(x0, 'FOUND')
                return
        elif np.linalg.norm(x0[:2] - self.goal) <= GOAL_TOL:   # reached B
            self.finish(x0, 'REACHED')
            return

        if self.stalled(x0):                             # not at B and has not moved for STALL_TIME
            self.get_logger().warn(f'STALLED: P moved less than {STALL_DIST} m in the last {STALL_TIME} s, stopping')
            self.finish(x0, 'STALLED')
            return

        if self.now() - self.t_start > T_MAX:
            self.get_logger().warn(f'TIMEOUT: no result after {T_MAX:.0f} s, stopping')
            self.finish(x0, 'TIMEOUT')
            return

        goal = self.goal
        if self.search_mode:
            goal = self.search_goal(x0)
            if goal is None:
                self.get_logger().warn('NO FRONTIER: nothing reachable is left to explore, stopping')
                self.finish(x0, 'NO FRONTIER')
                return

        if self.x_bar is None:                           # no guess yet: the car stands still (start, or after a failed solve)
            # This tick only builds and refines the first guess (~50-150 ms, once) and sends nothing.
            # Its time is not stored in solve_times (so delay compensation ignores it) and no tick is logged.
            # last_stamp = None: the next tick may solve on this same state without being skipped,
            # since no command was sent here that a second solve could overwrite.
            self.x_bar, self.u_bar = initial_guess(x0)
            self.x_bar, self.u_bar = refine_guess(x0, goal, self.x_bar, self.u_bar, self.obstacles, room=self.room,
                                                  v_prev=self.u_sent[0])
            self.last_stamp = None
            return

        age = self.now() - self.stamp                    # how old is the state the MPC starts from?
        self.ages.append(age)
        x_plan = self.predict_state(x0, age) if self.compensate else x0

        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x_plan, goal, self.x_bar, self.u_bar, self.obstacles, room=self.room,
                                 v_prev=self.u_sent[0])
        self.solve_times.append(time.perf_counter() - t0)

        if u_opt is None:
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
