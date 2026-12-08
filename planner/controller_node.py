"""Connects our code to Gazebo, and logs per-run metrics (completion time, uptime, computation time)."""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from model import L, DT
from mpc import initial_guess, solve_mpc, shift

GOAL = np.array([5.0, 0.0])
GOAL_TOL = 0.2

# Uptime stand-in: a step is "uptime" if the car's sensing disc covers at least one new grid cell.
CELL = 0.5             # grid resolution [m]            (CHANGE to your map resolution)
SENSE_RADIUS = 2.0     # sensor range [m]               (CHANGE to your sensor range)


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        self.state = None
        self.x_bar = None
        self.u_bar = None
        self.create_subscription(Odometry, '/car/odom', self.on_odom, 10)
        self.cmd_pub = self.create_publisher(Twist, '/car/cmd_vel', 10)
        self.create_timer(DT, self.on_timer)

        # ---- metrics ----
        self.t_start = None          # time at A (first control step)
        self.compute_total = 0.0     # cumulative solve_mpc time [s]
        self.n_solves = 0
        self.visited = set()         # grid cells already explored
        self.uptime_steps = 0        # control steps that explored new space
        self.done = False

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9    # sim time if use_sim_time:=true

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.state = (p.x, p.y, theta)

    def send(self, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))
        self.cmd_pub.publish(cmd)

    def update_uptime(self, x, y):
        r = int(SENSE_RADIUS / CELL)
        ix, iy = int(x // CELL), int(y // CELL)
        new = {(ix + i, iy + j)
               for i in range(-r, r + 1) for j in range(-r, r + 1)
               if math.hypot(i, j) * CELL <= SENSE_RADIUS} - self.visited
        if new:
            self.uptime_steps += 1
            self.visited |= new

    def report(self):
        t_complete = self.now() - self.t_start
        uptime = self.uptime_steps * DT
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'completion time (A -> B): {t_complete:6.2f} s\n'
            f'uptime                  : {uptime:6.2f} s  ({uptime / t_complete:.0%} of completion time)\n'
            f'cumulative computation  : {self.compute_total:6.3f} s over {self.n_solves} solves '
            f'(mean {1e3 * self.compute_total / max(self.n_solves, 1):.1f} ms)\n'
            '======================')

    def on_timer(self):
        if self.state is None or self.done:
            return
        x, y, theta = self.state
        x0 = np.array([x, y, theta])

        if self.t_start is None:                         # first step = the car is at A
            self.t_start = self.now()

        if np.linalg.norm(x0[:2] - GOAL) < GOAL_TOL:     # reached B
            self.send(0.0, 0.0)
            self.report()
            self.done = True
            return

        if self.x_bar is None:
            self.x_bar, self.u_bar = initial_guess(x0)

        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x0, GOAL, self.x_bar, self.u_bar)
        self.compute_total += time.perf_counter() - t0
        self.n_solves += 1

        if u_opt is None:
            self.get_logger().warn('MPC failed, stopping and resetting the guess')
            self.send(0.0, 0.0)
            self.x_bar = None
            return

        v, delta = u_opt[0, 0], u_opt[1, 0]
        self.send(v, delta)
        self.x_bar, self.u_bar = shift(x_opt, u_opt)
        self.update_uptime(x, y)


def main():
    rclpy.init()
    rclpy.spin(Controller())


if __name__ == '__main__':
    main()