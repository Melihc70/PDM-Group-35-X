"""Connects our code to Gazebo, and logs per-run metrics.

Every DT seconds:  read the car state from /car/odom  ->  MPC decides (v, delta)
                   ->  send (v, omega) on /car/cmd_vel
The room (start, goal, obstacles) comes from scenarios.py, the same file the Gazebo world is generated from.
ROS parameters: scenario (default "stage1"), seed (default 0, only used for stage3 / stage4),
                compensate_delay (default true, see on_timer).
Metrics: completion time, uptime, computation time, closest distance to an obstacle,
age of the state the MPC works from. The driven path is saved to ~/pdm_runs/<scenario>_gazebo.csv.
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
from mpc import initial_guess, solve_mpc, shift
from scenarios import STAGES, R, R_D, GOAL_TOL, point_polygon_distance

# Uptime: a step is "uptime" if the car's detection disc (radius R_D) covers at least one new grid cell.
# Placeholder metric until the team decides the explored-space grid.
CELL = 0.5             # grid resolution [m]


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
        self.goal = np.array(scenario['goal'], dtype=float)
        self.obstacles = scenario['obstacles']
        self.get_logger().info(f"scenario {scenario['name']}: goal {scenario['goal']}, "
                               f"{len(self.obstacles)} obstacle(s), delay compensation {self.compensate}")

        self.state = None                                                 # (x, y, theta), unknown until the first message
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
        self.compute_total = 0.0     # cumulative solve_mpc time [s]
        self.n_solves = 0
        self.visited = set()         # grid cells already explored
        self.uptime_steps = 0        # control steps that explored new space
        self.d_min = math.inf        # closest distance from P to any obstacle so far [m]
        self.ages = []               # per tick: age of the state = now - odom stamp [s]
        self.solve_times = []        # per tick: solve_mpc time [s]
        self.last_sign = 0           # sign of the last non-zero v sent (+1 forward, -1 reverse)
        self.direction_changes = 0   # how often v changed sign (forward <-> reverse)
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
        stamp = msg.header.stamp
        self.stamp = stamp.sec + stamp.nanosec * 1e-9       # when Gazebo measured this state (sim time)

    def send(self, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))      # omega = theta_dot from the bicycle model
        self.cmd_pub.publish(cmd)
        self.u_sent = np.array([v, delta], dtype=float)

    def update_uptime(self, x, y):
        r = int(R_D / CELL)
        ix, iy = int(x // CELL), int(y // CELL)
        new = {(ix + i, iy + j)
               for i in range(-r, r + 1) for j in range(-r, r + 1)
               if math.hypot(i, j) * CELL <= R_D} - self.visited
        if new:
            self.uptime_steps += 1
            self.visited |= new

    def log_row(self, x0, v, delta):
        """One CSV row: time since A, state used by the MPC, input sent."""
        t = self.now() - self.t_start
        self.csv.write(f'{t:.3f},{x0[0]:.4f},{x0[1]:.4f},{x0[2]:.4f},{v:.4f},{delta:.4f}\n')
        self.csv.flush()                                 # keep the file complete even after Ctrl+C

    def report(self):
        t_complete = self.now() - self.t_start
        uptime = self.uptime_steps * DT
        safe = 'OK' if self.d_min >= R else f'COLLISION RISK, < R = {R} m'
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'completion time (A -> B): {t_complete:6.2f} s\n'
            f'uptime                  : {uptime:6.2f} s  ({uptime / t_complete:.0%} of completion time)\n'
            f'cumulative computation  : {self.compute_total:6.3f} s over {self.n_solves} solves '
            f'(mean {1e3 * self.compute_total / max(self.n_solves, 1):.1f} ms)\n'
            f'closest distance to an obstacle: {self.d_min:.3f} m ({safe})\n'
            f'direction changes       : {self.direction_changes} (v changed sign {self.direction_changes} times)\n'
            f'state age               : mean {1e3 * np.mean(self.ages):.0f} ms, max {1e3 * np.max(self.ages):.0f} ms\n'
            f'solve time              : mean {1e3 * np.mean(self.solve_times):.0f} ms, '
            f'max {1e3 * np.max(self.solve_times):.0f} ms, '
            f'{sum(t > DT for t in self.solve_times)} of {len(self.solve_times)} ticks longer than DT\n'
            '======================')

    def on_timer(self):
        """One control step."""
        if self.state is None or self.done:
            return                                       # no state from Gazebo yet, or finished
        x, y, theta = self.state
        x0 = np.array([x, y, theta])

        if self.t_start is None:                         # first step = the car is at A
            self.t_start = self.now()

        # collision check: distance from P to every obstacle, keep the minimum (must stay >= R)
        for poly in self.obstacles:
            self.d_min = min(self.d_min, point_polygon_distance(x0[:2], poly))

        if np.linalg.norm(x0[:2] - self.goal) <= GOAL_TOL:   # reached B
            self.send(0.0, 0.0)
            self.log_row(x0, 0.0, 0.0)
            self.report()
            self.done = True
            return

        self.ages.append(self.now() - self.stamp)        # how old is the state the MPC starts from?

        # Computation delay compensation (not on the slides; source: Findeisen & Allgoewer,
        # "Computational delay in nonlinear model predictive control", IFAC ADCHEM 2004, check before citing).
        # The old command keeps driving the car while the MPC solves, so the measured x0 is already in the past
        # when the new command arrives. Predict where the car will be then, with the model and the old command:
        #   delay = state age + expected solve time (= last solve time; DT/2 at the first tick), clipped to [0, DT]
        # x0 itself is still used for the goal check, the clearance and the CSV.
        x_plan = x0
        if self.compensate:
            expected_solve = self.solve_times[-1] if self.solve_times else DT / 2
            delay = float(np.clip(self.ages[-1] + expected_solve, 0.0, DT))
            x_plan = step(x0, self.u_sent, dt=delay)

        if self.x_bar is None:
            self.x_bar, self.u_bar = initial_guess(x_plan)

        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x_plan, self.goal, self.x_bar, self.u_bar, self.obstacles)
        self.solve_times.append(time.perf_counter() - t0)
        self.compute_total += self.solve_times[-1]
        self.n_solves += 1

        if u_opt is None:
            self.get_logger().warn('MPC failed, stopping and resetting the guess')
            self.send(0.0, 0.0)
            self.log_row(x0, 0.0, 0.0)
            self.x_bar = None
            return

        v, delta = u_opt[0, 0], u_opt[1, 0]              # apply only the first input (receding horizon)
        sign = int(np.sign(round(v, 3)))                 # round: ignore v of about 0
        if sign != 0:
            if self.last_sign != 0 and sign != self.last_sign:
                self.direction_changes += 1
            self.last_sign = sign
        self.send(v, delta)
        self.log_row(x0, v, delta)
        self.x_bar, self.u_bar = shift(x_opt, u_opt)     # warm start for the next step
        self.update_uptime(x, y)


def main():
    rclpy.init()
    rclpy.spin(Controller())


if __name__ == '__main__':
    main()
