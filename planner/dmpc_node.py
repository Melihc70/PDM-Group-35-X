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
from scenarios import STAGES, R, GOAL_TOL
from search import direction_changes
from dmpc import T_MAX, standing_plan, plot_dmpc

matplotlib.use("Agg")


class DmpcController(Node):
    def __init__(self):
        super().__init__('dmpc_controller')

        # ---- scenario ----
        name = self.declare_parameter('scenario', 'stage5').value
        self.avoid = self.declare_parameter('avoid', True).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        self.scenario = STAGES[name]()
        self.goals = [np.array(goal, dtype=float) for goal in self.scenario['goals']]
        self.robots = range(len(self.goals))
        self.get_logger().info(f"scenario {self.scenario['name']}: {len(self.goals)} cars, "
                               f"robot-robot constraint {self.avoid}, delay compensation {self.compensate}")

        # ---- cars ----
        self.states = [None for _ in self.robots]
        self.stamps = [None for _ in self.robots]
        self.last_stamps = None
        self.x_bars = None
        self.u_bars = None
        self.u_sent = [np.zeros(2) for _ in self.robots]
        self.cmd_pubs = []
        for i in self.robots:
            self.create_subscription(Odometry, f'/car{i}/odom', lambda msg, i=i: self.on_odom(msg, i), 1)
            self.cmd_pubs.append(self.create_publisher(Twist, f'/car{i}/cmd_vel', 10))
        self.create_timer(DT, self.on_timer)

        # ---- metrics ----
        self.t_start = None
        self.arrival = [None for _ in self.robots]
        self.closest = math.inf
        self.tick_times = []
        self.skipped = 0
        self.vs = [[] for _ in self.robots]
        self.positions = [[] for _ in self.robots]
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

    def log_tick(self, t, xs):
        for i in self.robots:
            v, delta = self.u_sent[i]
            self.vs[i].append(v)
            self.positions[i].append(xs[i][:2].copy())
            self.csv.write(f'{t:.3f},{i},{xs[i][0]:.4f},{xs[i][1]:.4f},{xs[i][2]:.4f},{v:.4f},{delta:.4f}\n')
        self.csv.flush()
        for i in self.robots:
            for j in self.robots:
                if i < j:
                    self.closest = min(self.closest, np.linalg.norm(xs[i][:2] - xs[j][:2]))

    def report(self, result):
        times = " / ".join("-" if a is None else f"{a:.2f}" for a in self.arrival)
        safe = 'OK' if self.closest >= 2 * R else f'COLLISION RISK, < 2R = {2 * R} m'
        n = len(self.tick_times)
        self.get_logger().info(
            '\n===== RUN RESULT =====\n'
            f'result: {result}\n'
            f'arrival time per car    : {times} s\n'
            f'closest distance between the cars: {self.closest:.4f} m ({safe})\n'
            f'direction changes per car: {[direction_changes(v) for v in self.vs]}\n'
            f'computation per tick (all cars): mean {1e3 * np.mean(self.tick_times):.0f} ms, '
            f'max {1e3 * np.max(self.tick_times):.0f} ms, {sum(t > DT for t in self.tick_times)} of {n} ticks longer than DT\n'
            f'skipped ticks (no new state): {self.skipped}\n'
            '======================')

    def finish(self, t, xs, result):
        for i in self.robots:
            self.send(i, 0.0, 0.0)
        self.log_tick(t, xs)
        self.report(result)
        self.done = True
        plot_dmpc(self.scenario, [np.array(p) for p in self.positions],
                  f"~/pdm_runs/{self.scenario['name']}_gazebo.png",
                  f"{self.scenario['name']} in Gazebo: {result}, robot-robot constraint {self.avoid}")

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

        for i in self.robots:
            if self.arrival[i] is None and np.linalg.norm(xs[i][:2] - self.goals[i]) <= GOAL_TOL:
                self.arrival[i] = t
                self.send(i, 0.0, 0.0)
        if all(a is not None for a in self.arrival):
            self.finish(t, xs, 'REACHED')
            return
        if t > T_MAX:
            self.get_logger().warn(f'TIMEOUT: not every car arrived after {T_MAX:.0f} s, stopping')
            self.finish(t, xs, 'TIMEOUT')
            return

        if self.x_bars is None:
            self.x_bars, self.u_bars = [], []
            for i in self.robots:
                others = [standing_plan(xs[j])[:2] for j in self.robots if j != i] if self.avoid else []
                x_bar, u_bar = initial_guess(xs[i])
                x_bar, u_bar = refine_guess(xs[i], self.goals[i], x_bar, u_bar, others=others)
                self.x_bars.append(x_bar)
                self.u_bars.append(u_bar)
            self.last_stamps = None
            return

        tick_start = time.perf_counter()
        shared_plans = [standing_plan(xs[i])[:2] if self.arrival[i] is not None else self.x_bars[i][:2].copy()
                        for i in self.robots]
        for i in self.robots:
            if self.arrival[i] is not None:
                continue
            x_plan = self.predict_state(i, xs[i]) if self.compensate else xs[i]
            others = [shared_plans[j] for j in self.robots if j != i] if self.avoid else []
            u_opt, x_opt = solve_mpc(x_plan, self.goals[i], self.x_bars[i], self.u_bars[i], others=others,
                                     v_prev=self.u_sent[i][0])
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
