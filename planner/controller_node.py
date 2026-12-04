"""Connects our code to Gazebo.

Every DT seconds:  read the car state from /car/odom  ->  MPC decides (v, delta)
                   ->  send (v, omega) on /car/cmd_vel
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from model import L, DT
from mpc import initial_guess, solve_mpc, shift

GOAL = np.array([5.0, 0.0])    # goal position B = [x_B, y_B] in the odom frame (CHANGE THIS)
GOAL_TOL = 0.2                 # stop when closer than this to the goal [m]


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        self.state = None                                                 # (x, y, theta), unknown until the first message
        self.x_bar = None                                                 # MPC guess trajectory, created on the first step
        self.u_bar = None
        self.create_subscription(Odometry, '/car/odom', self.on_odom, 10)
        self.cmd_pub = self.create_publisher(Twist, '/car/cmd_vel', 10)
        self.create_timer(DT, self.on_timer)

    def on_odom(self, msg):
        """Store the latest state. Heading: quaternion -> angle theta."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.state = (p.x, p.y, theta)

    def send(self, v, delta):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(v / L * math.tan(delta))   # omega = theta_dot from the bicycle model
        self.cmd_pub.publish(cmd)

    def on_timer(self):
        """One control step."""
        if self.state is None:
            return                                       # no state from Gazebo yet
        x, y, theta = self.state
        x0 = np.array([x, y, theta])

        # Goal reached: stop.
        if np.linalg.norm(x0[:2] - GOAL) < GOAL_TOL:
            self.send(0.0, 0.0)
            return

        # First step: build the initial guess from the current state.
        if self.x_bar is None:
            self.x_bar, self.u_bar = initial_guess(x0)

        u_opt, x_opt = solve_mpc(x0, GOAL, self.x_bar, self.u_bar)

        if u_opt is None:
            self.get_logger().warn('MPC failed, stopping and resetting the guess')
            self.send(0.0, 0.0)
            self.x_bar = None                            # rebuild the guess from the measured state next step
            return

        v, delta = u_opt[0, 0], u_opt[1, 0]              # only the FIRST input is applied
        self.send(v, delta)
        self.x_bar, self.u_bar = shift(x_opt, u_opt)     # warm start for the next step

        self.get_logger().info(
            f'x = {x:5.2f}  y = {y:5.2f}  theta = {math.degrees(theta):7.1f} deg  '
            f'v = {v:4.2f}  delta = {math.degrees(delta):6.1f} deg')


def main():
    rclpy.init()
    rclpy.spin(Controller())


if __name__ == '__main__':
    main()