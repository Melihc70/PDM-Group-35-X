import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from model import step, L, DT
from scenarios import make_scenario, R
from fleet import Fleet
from results import metrics, plot_run


class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller')

        # ---- scenario ----
        name = self.declare_parameter('scenario', 'stage1').value
        seed = self.declare_parameter('seed', 0).value
        avoid = self.declare_parameter('avoid', True).value
        explore = self.declare_parameter('explore', 'frontier').value
        n_cars = self.declare_parameter('cars', 4).value
        self.compensate = self.declare_parameter('compensate_delay', True).value
        self.scenario = make_scenario(name, seed, n_cars)
        self.fleet = Fleet(self.scenario, avoid, explore)
        self.cars = self.fleet.cars
        self.run_name = self.scenario['name'] + ('_random' if explore == 'random' else '')
        self.get_logger().info(f"scenario {self.scenario['name']}: {len(self.cars)} car(s), exploration {explore}, "
                               f"robot-robot constraint {avoid}, delay compensation {self.compensate}")

        # ---- ROS ----
        self.states = [None for _ in self.cars]
        self.stamps = [None for _ in self.cars]
        self.last_stamps = None
        self.sent = [np.zeros(2) for _ in self.cars]
        self.cmd_pubs = []
        for i in self.cars:
            self.create_subscription(Odometry, f'/car{i}/odom', lambda msg, i=i: self.on_odom(msg, i), 1)
            self.cmd_pubs.append(self.create_publisher(Twist, f'/car{i}/cmd_vel', 10))
        self.create_timer(DT, self.on_timer)

        # ---- log ----
        self.t_start = None
        self.paths = [[] for _ in self.cars]
        self.vs = [[] for _ in self.cars]
        self.ages = []
        self.tick_times = []
        self.skipped = 0
        self.done = False
        folder = os.path.expanduser('~/pdm_runs')
        os.makedirs(folder, exist_ok=True)
        self.csv = open(os.path.join(folder, f"{self.run_name}_gazebo.csv"), 'w')
        self.csv.write('t,car,x,y,theta,v,delta\n')

    # ---- messages in and out ----

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg, i):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.states[i] = (p.x, p.y, theta)
        self.stamps[i] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def send(self, i, command):
        v, delta = command
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))
        self.cmd_pubs[i].publish(cmd)
        self.sent[i] = np.array(command, dtype=float)

    def predict_state(self, i, x):
        expected_tick = self.tick_times[-1] if self.tick_times else DT / 2
        delay = float(np.clip(self.now() - self.stamps[i] + expected_tick, 0.0, DT))
        return step(x, self.sent[i], dt=delay)

    # ---- one control step, every 0.1 s ----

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
        self.ages += [self.now() - stamp for stamp in self.stamps]

        x_plans = [self.predict_state(i, xs[i]) for i in self.cars] if self.compensate else xs
        start = time.perf_counter()
        result = self.fleet.update(t, xs, x_plans)
        self.tick_times.append(time.perf_counter() - start)

        commands = self.fleet.commands if result is None else [np.zeros(2) for _ in self.cars]
        for i in self.cars:
            self.send(i, commands[i])
            self.paths[i].append(xs[i].copy())
            self.vs[i].append(commands[i][0])
            self.csv.write(f'{t:.3f},{i},{xs[i][0]:.4f},{xs[i][1]:.4f},{xs[i][2]:.4f},'
                           f'{commands[i][0]:.4f},{commands[i][1]:.4f}\n')
        self.csv.flush()
        if result is not None:
            self.finish(t, result)

    # ---- end of the run: report and plot ----

    def finish(self, t, result):
        self.done = True
        paths = [np.array(path) for path in self.paths]
        m = metrics(self.scenario, paths, self.vs)
        fleet = self.fleet

        def per_car(values):
            return " / ".join("-" if value is None else f"{value:.2f}" for value in values)

        def distance_line(label, d, limit):
            if d >= limit:
                verdict = "OK"
            elif d >= limit - 0.02:
                verdict = "GRAZE: less than 2 cm inside the soft constraint"
            else:
                verdict = f"COLLISION RISK, < {limit} m"
            return f'{label}: {d:.4f} m ({verdict})\n'

        text = f'\n===== RUN RESULT =====\nresult: {result}\ntime: {t:.2f} s\n'
        if fleet.search_mode:
            explored = 100 * (fleet.explored & fleet.free).sum() / fleet.free.sum()
            text += f'explored: {explored:.0f} % of the free cells\nlegs per car: {fleet.legs}\n'
        else:
            text += f'arrival time per car: {per_car(fleet.arrival)} s\n'
        text += f'driven length per car: {per_car(m["lengths"])} m\n'
        if len(self.cars) > 1:
            text += distance_line('closest distance between the cars', m['closest_car'], 2 * R)
        if self.scenario['obstacles']:
            text += distance_line('closest distance to an obstacle', m['closest_obstacle'], R)
        if 'room' in self.scenario:
            text += distance_line('closest distance to a wall', m['closest_wall'], R)
        times = self.tick_times[1:]
        text += (f'direction changes per car: {m["direction_changes"]}\n'
                 f'backups per car: {fleet.backups}\n'
                 f'state age: mean {1e3 * np.mean(self.ages):.0f} ms, max {1e3 * np.max(self.ages):.0f} ms\n'
                 f'computation per tick: mean {1e3 * np.mean(times):.0f} ms, max {1e3 * np.max(times):.0f} ms, '
                 f'{sum(tick > DT for tick in times)} of {len(times)} ticks longer than DT\n'
                 f'skipped ticks (no new state): {self.skipped}\n'
                 '======================')
        self.get_logger().info(text)
        explored_map = fleet.explored & fleet.free if fleet.search_mode else None
        plot_run(self.scenario, paths, f"~/pdm_runs/{self.run_name}_gazebo.png",
                 f"{self.run_name} in Gazebo: {result}", explored_map)


# ---- start the node ----

def main():
    rclpy.init()
    node = ControllerNode()
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
