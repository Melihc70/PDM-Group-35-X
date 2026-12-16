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
from search import (make_grid, mark_explored, choose_route, follow_point, stalled, backup_point, wall_distance,
                    direction_changes, LOOKAHEAD, REACH, BACKUP_TICKS, T_MAX as SEARCH_T_MAX)
from dmpc import T_MAX, standing_plan, plot_dmpc, plot_search_dmpc

matplotlib.use("Agg")


class DmpcController(Node):
    def __init__(self):
        super().__init__('dmpc_controller')

        # ---- scenario ----
        name = self.declare_parameter('scenario', 'stage5').value
        seed = self.declare_parameter('seed', 0).value
        self.avoid = self.declare_parameter('avoid', True).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        self.scenario = STAGES[name](seed=seed) if name == 'stage6' else STAGES[name]()
        self.cars = range(len(self.scenario['starts']))
        self.obstacles = self.scenario['obstacles']
        self.room = self.scenario.get('room')
        self.search_mode = 'target' in self.scenario
        if self.search_mode:
            self.target = np.array(self.scenario['target'], dtype=float)
            self.X, self.Y, self.free = make_grid(self.scenario)
            self.explored = np.zeros_like(self.free)
            self.paths = [None for _ in self.cars]
            self.legs = [0 for _ in self.cars]
            self.t_max = SEARCH_T_MAX
        else:
            self.goals = [np.array(goal, dtype=float) for goal in self.scenario['goals']]
            self.t_max = T_MAX
        self.get_logger().info(f"scenario {self.scenario['name']}: {len(self.cars)} cars, "
                               f"robot-robot constraint {self.avoid}, delay compensation {self.compensate}")

        # ---- cars ----
        self.states = [None for _ in self.cars]
        self.stamps = [None for _ in self.cars]
        self.last_stamps = None
        self.x_bars = None
        self.u_bars = None
        self.u_sent = [np.zeros(2) for _ in self.cars]
        self.recents = [[] for _ in self.cars]
        self.backup_lefts = [0 for _ in self.cars]
        self.cmd_pubs = []
        for i in self.cars:
            self.create_subscription(Odometry, f'/car{i}/odom', lambda msg, i=i: self.on_odom(msg, i), 1)
            self.cmd_pubs.append(self.create_publisher(Twist, f'/car{i}/cmd_vel', 10))
        self.create_timer(DT, self.on_timer)

        # ---- metrics ----
        self.t_start = None
        self.arrival = [None for _ in self.cars]
        self.closest_car = math.inf
        self.closest_obstacle = math.inf
        self.closest_wall = math.inf
        self.backups = [0 for _ in self.cars]
        self.tick_times = []
        self.skipped = 0
        self.vs = [[] for _ in self.cars]
        self.positions = [[] for _ in self.cars]
        self.done = False

        # ---- driven paths (CSV) ----
        folder = os.path.expanduser('~/pdm_runs')
        os.makedirs(folder, exist_ok=True)
        self.csv = open(os.path.join(folder, f"{self.scenario['name']}_gazebo.csv"), 'w')
        self.csv.write('t,car,x,y,theta,v,delta\n')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg, i):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.states[i] = (p.x, p.y, theta)
        self.stamps[i] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def send(self, i, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))
        self.cmd_pubs[i].publish(cmd)
        self.u_sent[i] = np.array([v, delta], dtype=float)

    def predict_state(self, i, x0):
        expected_solve = self.tick_times[-1] if self.tick_times else DT / 2
        delay = float(np.clip(self.now() - self.stamps[i] + expected_solve, 0.0, DT))
        return step(x0, self.u_sent[i], dt=delay)

    def car_goal(self, i, x):
        if not self.search_mode and self.arrival[i] is not None:
            return self.goals[i]
        p = x[:2]
        self.recents[i].append(p.copy())
        if self.backup_lefts[i] == 0 and stalled(self.recents[i]):
            self.get_logger().warn(f'car {i} STUCK: backing up')
            self.backup_lefts[i] = BACKUP_TICKS
            self.backups[i] += 1
            self.recents[i] = []
        if self.backup_lefts[i] > 0:
            self.backup_lefts[i] -= 1
            return backup_point(x)
        if not self.search_mode:
            return self.goals[i]
        if self.paths[i] is None or np.linalg.norm(p - self.paths[i][-1]) <= REACH:
            claimed = [self.paths[j][-1] for j in self.cars if j != i and self.paths[j] is not None]
            cells = choose_route(self.free, self.explored, self.X, self.Y, x, self.scenario, REACH, claimed)
            if cells is None:
                return None
            self.paths[i] = np.array([(self.X[cell], self.Y[cell]) for cell in cells])
            self.legs[i] += 1
        return follow_point(self.paths[i], p, LOOKAHEAD)

    def log_tick(self, t, xs):
        for i in self.cars:
            v, delta = self.u_sent[i]
            self.vs[i].append(v)
            self.positions[i].append(xs[i][:2].copy())
            self.csv.write(f'{t:.3f},{i},{xs[i][0]:.4f},{xs[i][1]:.4f},{xs[i][2]:.4f},{v:.4f},{delta:.4f}\n')
            for obstacle in self.obstacles:
                self.closest_obstacle = min(self.closest_obstacle, point_polygon_distance(xs[i][:2], obstacle))
            if self.room is not None:
                self.closest_wall = min(self.closest_wall, wall_distance(xs[i][:2], self.room))
        self.csv.flush()
        for i in self.cars:
            for j in self.cars:
                if i < j:
                    self.closest_car = min(self.closest_car, np.linalg.norm(xs[i][:2] - xs[j][:2]))

    def report(self, t, result):
        def safe(distance, limit):
            return 'OK' if distance >= limit else f'COLLISION RISK, < {limit} m'

        n = len(self.tick_times)
        text = ('\n===== RUN RESULT =====\n'
                f'result: {result}\n'
                f'time                    : {t:6.2f} s\n')
        if self.search_mode:
            explored_percent = 100 * (self.explored & self.free).sum() / self.free.sum()
            text += (f'explored                : {explored_percent:.0f} % of the free cells\n'
                     f'legs per car            : {self.legs}\n')
        else:
            text += f'arrival time per car    : {" / ".join("-" if a is None else f"{a:.2f}" for a in self.arrival)} s\n'
        text += f'closest distance between the cars: {self.closest_car:.4f} m ({safe(self.closest_car, 2 * R)})\n'
        if self.obstacles:
            text += f'closest distance to an obstacle: {self.closest_obstacle:.4f} m ({safe(self.closest_obstacle, R)})\n'
        if self.room is not None:
            text += f'closest distance to a wall: {self.closest_wall:.4f} m ({safe(self.closest_wall, R)})\n'
        text += (f'direction changes per car: {[direction_changes(v) for v in self.vs]}\n'
                 f'backups per car         : {self.backups}\n'
                 f'computation per tick (all cars): mean {1e3 * np.mean(self.tick_times):.0f} ms, '
                 f'max {1e3 * np.max(self.tick_times):.0f} ms, {sum(t > DT for t in self.tick_times)} of {n} ticks longer than DT\n'
                 f'skipped ticks (no new state): {self.skipped}\n'
                 '======================')
        self.get_logger().info(text)

    def finish(self, t, xs, result):
        for i in self.cars:
            self.send(i, 0.0, 0.0)
        self.log_tick(t, xs)
        self.report(t, result)
        self.done = True
        paths = [np.array(p) for p in self.positions]
        filename = f"~/pdm_runs/{self.scenario['name']}_gazebo.png"
        title = f"{self.scenario['name']} in Gazebo: {result}"
        if self.search_mode:
            plot_search_dmpc(self.scenario, paths, self.explored & self.free, filename, title)
        else:
            plot_dmpc(self.scenario, paths, filename, title)

    def on_timer(self):
        if self.done or any(state is None for state in self.states):
            return
        if self.stamps == self.last_stamps:
            self.skipped += 1
            return
        self.last_stamps = list(self.stamps)
        xs = [np.array(state) for state in self.states]
        if self.t_start is None:
            self.t_start = self.now()
        t = self.now() - self.t_start

        if self.search_mode:
            for x in xs:
                mark_explored(self.X, self.Y, self.explored, x[:2])
            seeing = [i for i in self.cars if np.linalg.norm(xs[i][:2] - self.target) <= R_D]
            if seeing:
                self.finish(t, xs, f'FOUND by car {seeing[0]}')
                return
        else:
            for i in self.cars:
                if self.arrival[i] is None and np.linalg.norm(xs[i][:2] - self.goals[i]) <= GOAL_TOL:
                    self.arrival[i] = t
                    self.send(i, 0.0, 0.0)
            if all(a is not None for a in self.arrival):
                self.finish(t, xs, 'REACHED')
                return
        if t > self.t_max:
            self.get_logger().warn(f'TIMEOUT: no result after {self.t_max:.0f} s, stopping')
            self.finish(t, xs, 'TIMEOUT')
            return

        goals = [self.car_goal(i, xs[i]) for i in self.cars]
        if any(goal is None for goal in goals):
            self.get_logger().warn('NO FRONTIER: nothing reachable is left to explore, stopping')
            self.finish(t, xs, 'NO FRONTIER')
            return

        if self.x_bars is None:
            self.x_bars, self.u_bars = [], []
            for i in self.cars:
                others = [standing_plan(xs[j])[:2] for j in self.cars if j != i] if self.avoid else []
                x_bar, u_bar = initial_guess(xs[i])
                x_bar, u_bar = refine_guess(xs[i], goals[i], x_bar, u_bar, self.obstacles, room=self.room,
                                            others=others)
                self.x_bars.append(x_bar)
                self.u_bars.append(u_bar)
            self.last_stamps = None
            return

        tick_start = time.perf_counter()
        shared_plans = [standing_plan(xs[i])[:2] if self.arrival[i] is not None else self.x_bars[i][:2].copy()
                        for i in self.cars]
        for i in self.cars:
            if self.arrival[i] is not None:
                continue
            x_plan = self.predict_state(i, xs[i]) if self.compensate else xs[i]
            others = [shared_plans[j] for j in self.cars if j != i] if self.avoid else []
            u_opt, x_opt = solve_mpc(x_plan, goals[i], self.x_bars[i], self.u_bars[i], self.obstacles, room=self.room,
                                     v_prev=self.u_sent[i][0], others=others)
            if u_opt is None:
                self.get_logger().warn(f'MPC failed for car {i}, it stops this tick')
                self.send(i, 0.0, 0.0)
                continue
            self.send(i, u_opt[0, 0], u_opt[1, 0])
            self.x_bars[i], self.u_bars[i] = shift(x_opt, u_opt)
        self.tick_times.append(time.perf_counter() - tick_start)
        self.log_tick(t, xs)


def main():
    rclpy.init()
    rclpy.spin(DmpcController())


if __name__ == '__main__':
    main()
