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
from search import (make_grid, mark_explored, frontier, choose_route, follow_point,
                    wall_distance, plot_search, LOOKAHEAD, REACH, T_MAX,
                    stalled, backup_point, STALL_TICKS, BACKUP_TICKS)

matplotlib.use("Agg")


class Controller(Node):
    def __init__(self):
        super().__init__('controller')

        # ---- scenario ----
        name = self.declare_parameter('scenario', 'stage1').value
        seed = self.declare_parameter('seed', 0).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        if name in ('stage1', 'stage2'):
            scenario = STAGES[name]()
        else:
            scenario = STAGES[name](seed=seed)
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

        self.state = None
        self.stamp = None
        self.last_stamp = None
        self.x_bar = None
        self.u_bar = None
        self.u_sent = np.zeros(2)
        self.create_subscription(Odometry, '/car/odom', self.on_odom, 1)
        self.cmd_pub = self.create_publisher(Twist, '/car/cmd_vel', 10)
        self.create_timer(DT, self.on_timer)

        # ---- metrics ----
        self.t_start = None
        self.ages = []
        self.solve_times = []
        self.d_min = math.inf
        self.last_sign = 0
        self.direction_changes = 0
        self.skipped = 0
        self.recent = []
        self.positions = []
        self.backup_left = 0
        self.backups = 0
        self.wall_min = math.inf
        self.done = False

        # ---- driven path (CSV) ----
        folder = os.path.expanduser('~/pdm_runs')
        os.makedirs(folder, exist_ok=True)
        self.csv = open(os.path.join(folder, f"{scenario['name']}_gazebo.csv"), 'w')
        self.csv.write('t,x,y,theta,v,delta\n')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.state = (p.x, p.y, theta)
        self.stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def send(self, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))
        self.cmd_pub.publish(cmd)
        self.u_sent = np.array([v, delta], dtype=float)

    def predict_state(self, x0, age):
        expected_solve = self.solve_times[-1] if self.solve_times else DT / 2
        delay = float(np.clip(age + expected_solve, 0.0, DT))
        return step(x0, self.u_sent, dt=delay)

    def log_tick(self, x0, v, delta):
        for poly in self.obstacles:
            self.d_min = min(self.d_min, point_polygon_distance(x0[:2], poly))
        sign = int(np.sign(round(v, 3)))
        if sign != 0:
            if self.last_sign != 0 and sign != self.last_sign:
                self.direction_changes += 1
            self.last_sign = sign
        self.positions.append(x0[:2].copy())
        if self.room is not None:
            self.wall_min = min(self.wall_min, wall_distance(x0[:2], self.room))
        t = self.now() - self.t_start
        self.csv.write(f'{t:.3f},{x0[0]:.4f},{x0[1]:.4f},{x0[2]:.4f},{v:.4f},{delta:.4f}\n')
        self.csv.flush()
        self.recent = (self.recent + [x0[:2].copy()])[-STALL_TICKS:]

    def report(self, result):
        t_complete = self.now() - self.t_start
        total, n = sum(self.solve_times), len(self.solve_times)
        safe = 'OK' if self.d_min >= R else f'COLLISION RISK, < R = {R} m'
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'result: {result}\n'
            f'completion time         : {t_complete:6.2f} s\n'
            f'cumulative computation  : {total:6.3f} s over {n} solves (mean {1e3 * total / max(n, 1):.1f} ms)\n'
            f'closest distance to an obstacle: {self.d_min:.4f} m ({safe})\n'
            f'direction changes       : {self.direction_changes} (v changed sign {self.direction_changes} times)\n'
            f'backups (stuck)         : {self.backups}\n'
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
                f'closest distance to a wall: {self.wall_min:.4f} m ({safe})\n')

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
            cells = choose_route(self.free, self.explored, self.X, self.Y, x0, self.scenario, REACH)
            if cells is None:
                return None
            self.path = np.array([(self.X[cell], self.Y[cell]) for cell in cells])
            self.legs += 1
        return follow_point(self.path, p, LOOKAHEAD)

    def on_timer(self):
        if self.state is None or self.done:
            return
        if self.stamp == self.last_stamp:
            self.skipped += 1
            return
        self.last_stamp = self.stamp
        x0 = np.array(self.state)
        if self.t_start is None:
            self.t_start = self.now()

        if self.search_mode:
            mark_explored(self.X, self.Y, self.explored, x0[:2])
            if self.start_frontier is None:
                self.start_frontier = frontier(self.free, self.explored)
            if np.linalg.norm(x0[:2] - self.target) <= R_D:
                self.finish(x0, 'FOUND')
                return
        elif np.linalg.norm(x0[:2] - self.goal) <= GOAL_TOL:
            self.finish(x0, 'REACHED')
            return

        if self.backup_left == 0 and stalled(self.recent + [x0[:2]]):
            self.get_logger().warn('STUCK: backing up')
            self.backup_left = BACKUP_TICKS
            self.backups += 1
            self.recent = []

        if self.now() - self.t_start > T_MAX:
            self.get_logger().warn(f'TIMEOUT: no result after {T_MAX:.0f} s, stopping')
            self.finish(x0, 'TIMEOUT')
            return

        goal = self.goal
        if self.backup_left > 0:
            goal = backup_point(x0)
            self.backup_left -= 1
        elif self.search_mode:
            goal = self.search_goal(x0)
            if goal is None:
                self.get_logger().warn('NO FRONTIER: nothing reachable is left to explore, stopping')
                self.finish(x0, 'NO FRONTIER')
                return

        if self.x_bar is None:
            self.x_bar, self.u_bar = initial_guess(x0)
            self.x_bar, self.u_bar = refine_guess(x0, goal, self.x_bar, self.u_bar, self.obstacles, room=self.room,
                                                  v_prev=self.u_sent[0])
            self.last_stamp = None
            return

        age = self.now() - self.stamp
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

        v, delta = u_opt[0, 0], u_opt[1, 0]
        self.send(v, delta)
        self.log_tick(x0, v, delta)
        self.x_bar, self.u_bar = shift(x_opt, u_opt)


def main():
    rclpy.init()
    rclpy.spin(Controller())


if __name__ == '__main__':
    main()
