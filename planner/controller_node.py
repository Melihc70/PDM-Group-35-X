"""Connects our code to Gazebo, and logs per-run metrics (completion time, uptime, computation time).

Two modes (ROS parameter `mode`):
  target      : MPC straight to the target GOAL (as before, now with obstacle avoidance).
  random_walk : MPC to random waypoints until the target is within SWITCH_DIST and in line of sight,
                then MPC to the target (see random_walk.py).

LISTEN: /car/odom  (nav_msgs/Odometry)                -> car state
        /obstacles (visualization_msgs/MarkerArray)   -> obstacles (same format as goals.py / obstacle_publisher.py)
TALK  : /car/cmd_vel (geometry_msgs/Twist)            -> (v, omega)

Usage:
    python3 obstacle_publisher.py --config world.json                                  # obstacles on /obstacles
    python3 controller_node.py --ros-args -p world:=world.json                         # MPC to the target
    python3 controller_node.py --ros-args -p world:=world.json -p mode:=random_walk    # random walk first
Optional: -p goal_x:=4.0 -p goal_y:=3.0 -p switch_dist:=3.0 -p margin:=0.1 -p seed:=1 -p use_sim_time:=true
(write floats with a dot: ROS refuses -p goal_x:=4 for a float parameter)
The world json gives the walls (bounds) and the robot size, and its obstacles are used until the
first /obstacles message arrives. Without a world json, obstacles only come from /obstacles and there are no walls.
"""
import json
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from visualization_msgs.msg import MarkerArray
from model import L, DT, V_MAX
from mpc import initial_guess, solve_mpc, shift, convex_obstacles
from goals import markers_to_obstacles, robot_radius, clearance
from random_walk import RandomWalk

GOAL = np.array([5.0, 0.0])     # target B (CHANGE with -p goal_x:=... -p goal_y:=...)
GOAL_TOL = 0.2

# Collision avoidance: the car is a circle around its rectangle (as in goals.py), plus a margin
# for the linearisation error, the straight lines between MPC steps, and odometry noise.
ROBOT_SIZE = [0.5, 0.3]         # [length, width] [m], overwritten by robot_size from the world json
MARGIN = 0.1                    # [m]
STALL_V = 0.05                  # guess with all |v| below this [m/s] counts as standing still (see on_timer)
SWITCH_DIST = 3.0               # random walk -> target when the target is this close and in line of sight [m]

# Uptime stand-in: a step is "uptime" if the car's sensing disc covers at least one new grid cell.
CELL = 0.5             # grid resolution [m]            (CHANGE to your map resolution)
SENSE_RADIUS = 2.0     # sensor range [m]               (CHANGE to your sensor range)


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        self.mode = self.declare_parameter('mode', 'target').value               # 'target' or 'random_walk'
        world = self.declare_parameter('world', '').value                        # json with bounds, robot_size, obstacles
        self.goal = np.array([self.declare_parameter('goal_x', float(GOAL[0])).value,
                              self.declare_parameter('goal_y', float(GOAL[1])).value])
        switch_dist = self.declare_parameter('switch_dist', SWITCH_DIST).value
        seed = self.declare_parameter('seed', -1).value                          # -1 = different walk every run
        margin = self.declare_parameter('margin', MARGIN).value                  # safety margin [m]
        if self.mode not in ('target', 'random_walk'):
            raise ValueError(f"mode must be 'target' or 'random_walk', not '{self.mode}'")
        cfg = {'bounds': None, 'robot_size': ROBOT_SIZE, 'obstacles': None}
        if world:
            with open(world) as f:
                cfg.update(json.load(f))
        self.bounds = cfg['bounds']
        if self.mode == 'random_walk' and self.bounds is None:
            raise ValueError('random_walk needs -p world:=<json> with "bounds" (the walls), '
                             'otherwise the random waypoints are not limited to the world')
        self.robot_r = robot_radius(*cfg['robot_size'])                         # circle around the car
        self.r_safe = self.robot_r + margin
        self.obstacles = None                                                    # raw obstacles (for metrics)
        self.convex = None                                                       # what the MPC avoids
        if cfg['obstacles'] is not None:
            self.set_obstacles(cfg['obstacles'])

        self.walk = None
        if self.mode == 'random_walk':
            self.walk = RandomWalk(self.goal, self.convex or [], self.bounds, self.r_safe, switch_dist,
                                   seed=None if seed < 0 else seed)

        self.state = None
        self.x_bar = None
        self.u_bar = None
        self.create_subscription(Odometry, '/car/odom', self.on_odom, 10)
        self.create_subscription(MarkerArray, '/obstacles', self.on_obstacles, 10)
        self.cmd_pub = self.create_publisher(Twist, '/car/cmd_vel', 10)
        self.create_timer(DT, self.on_timer)

        # ---- metrics ----
        self.t_start = None          # time at A (first control step)
        self.compute_total = 0.0     # cumulative solve_mpc time [s]
        self.n_solves = 0
        self.n_failed = 0            # solves that returned no solution
        self.visited = set()         # grid cells already explored
        self.uptime_steps = 0        # control steps that explored new space
        self.min_clear = math.inf    # closest the car circle came to an obstacle or wall [m] (< 0 = collision)
        self.done = False

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9    # sim time if use_sim_time:=true

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.state = (p.x, p.y, theta)

    def on_obstacles(self, msg):
        self.set_obstacles(markers_to_obstacles(msg))

    def set_obstacles(self, obstacles):
        self.obstacles = obstacles
        self.convex = convex_obstacles(obstacles)
        if getattr(self, 'walk', None) is not None:
            self.walk.set_obstacles(self.convex)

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
        share = f'{uptime / t_complete:.0%}' if t_complete > 0 else 'n/a'
        lines = ('\n===== RUN RESULT =====\n'
                 f'mode                    : {self.mode}\n'
                 f'completion time (A -> B): {t_complete:6.2f} s\n'
                 f'uptime                  : {uptime:6.2f} s  ({share} of completion time)\n'
                 f'cumulative computation  : {self.compute_total:6.3f} s over {self.n_solves} solves '
                 f'(mean {1e3 * self.compute_total / max(self.n_solves, 1):.1f} ms), {self.n_failed} failed\n'
                 f'min clearance           : {self.min_clear:6.3f} m  (car circle to obstacles/walls, < 0 = collision)\n')
        if self.walk is not None:
            t_switch = 'never' if self.walk.t_switch is None else f'{self.walk.t_switch - self.t_start:6.2f} s'
            lines += (f'switch to target at     : {t_switch}  ({self.walk.n_fallbacks} times back to the random walk)\n'
                      f'random waypoints        : {self.walk.n_waypoints} ({self.walk.n_timeouts} given up)\n')
        self.get_logger().info(lines + '======================')

    def on_timer(self):
        if self.state is None or self.done:
            return
        if self.mode == 'random_walk' and self.obstacles is None:
            self.get_logger().warn('random walk: no obstacles yet (world json or /obstacles), waiting',
                                   throttle_duration_sec=2.0)
            return
        x, y, theta = self.state
        x0 = np.array([x, y, theta])

        if self.t_start is None:                         # first step = the car is at A
            self.t_start = self.now()

        if self.obstacles is not None:                   # safety metric, on the real (not convex) obstacles
            self.min_clear = min(self.min_clear, clearance(x0[:2], self.obstacles, self.bounds or
                                                           [-math.inf, math.inf, -math.inf, math.inf])[0] - self.robot_r)

        if np.linalg.norm(x0[:2] - self.goal) < GOAL_TOL:     # reached B
            self.send(0.0, 0.0)
            self.report()
            self.done = True
            return

        goal = self.goal
        if self.walk is not None:
            mode_before = self.walk.mode
            goal = self.walk.goal(x0, self.now())
            if self.walk.mode != mode_before and self.walk.mode == 'to_target':
                self.get_logger().info(f'target in sight at {np.linalg.norm(x0[:2] - self.goal):.2f} m: '
                                       'switching from random walk to the target')
            elif self.walk.mode != mode_before:
                self.get_logger().warn('stuck on the way to the target: back to the random walk')

        if self.x_bar is None or np.all(np.abs(self.u_bar[0]) < STALL_V):
            # No guess, or a standing-still guess. Linearised at v = 0 the steering has no effect on the
            # heading (d theta = v/L tan(delta) dt), so the MPC can only plan straight lines and stays
            # stuck if the goal is to the side. Start again from a moving guess: forward if the goal is
            # in front of the car, reversing if it is behind.
            ahead = (goal - x0[:2]) @ np.array([math.cos(theta), math.sin(theta)]) >= 0
            self.x_bar, self.u_bar = initial_guess(x0, (1 if ahead else -1) * V_MAX / 2)
        # odom gives theta in [-pi, pi], the guess is continuous: move the guess by whole turns so it
        # starts at the same angle as the car, otherwise a wrap from +pi to -pi looks like a 360 deg error
        self.x_bar[2] += 2 * math.pi * round((theta - self.x_bar[2, 0]) / (2 * math.pi))

        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x0, goal, self.x_bar, self.u_bar,
                                 self.convex or [], self.bounds, self.r_safe)
        self.compute_total += time.perf_counter() - t0
        self.n_solves += 1

        if u_opt is None:
            self.n_failed += 1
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
    node = Controller()
    try:
        while rclpy.ok() and not node.done:          # stop spinning once the run is reported
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():                                   # Ctrl+C may have shut it down already
        rclpy.shutdown()


if __name__ == '__main__':
    main()
