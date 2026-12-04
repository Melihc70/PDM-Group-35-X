"""MPC for the kinematic bicycle, WITH one rectangular obstacle (stage 1).

Algorithm 1 of the preliminary report, lines 7-28, plus obstacle avoidance (lines 19-20)
and a trust region on the steering (see TRUST_DELTA).
No ROS imports here: the same file is used offline and in Gazebo.
"""
import numpy as np
import cvxpy as cp
from model import step, linearize, V_MAX, DELTA_MAX

N = 20                      # prediction horizon [steps] (N * DT = 2 s ahead)

Q = np.diag([1.0, 1.0])
R = np.diag([0.1, 0.1])
P = 10 * Q

TRUST_DELTA = np.deg2rad(5)

# ---- Rectangular obstacle (axis-aligned), in the same frame as /car/odom ----
OBSTACLE_CENTER = np.array([2.5, 0.0])   # CHANGE: pose from your world file [m]
OBSTACLE_SIZE = np.array([1.0, 1.0])     # full size in x and y [m]  (from the image: about 1 m x 1 m)
CAR_RADIUS = 0.35                        # car half-length/width, rounded up [m]
SAFETY = 0.10                            # extra margin [m]
LEAD = 0.20                              # constrain a bit before/after the box in x [m]

# Box inflated by the car size, so the car's reference point can be treated as a point.
_half = OBSTACLE_SIZE / 2 + CAR_RADIUS + SAFETY
XMIN, XMAX = OBSTACLE_CENTER[0] - _half[0], OBSTACLE_CENTER[0] + _half[0]
YMIN, YMAX = OBSTACLE_CENTER[1] - _half[1], OBSTACLE_CENTER[1] + _half[1]

SLACK_WEIGHT = 1e4           # penalty on violating the obstacle constraint (soft constraint)
GUESS_STEER = np.deg2rad(3)  # small initial steering offset: picks a side to pass on (+ = left/above)


def initial_guess(x0):
    """Drive at half speed with a small steering offset, rolled out with the nonlinear model."""
    u_bar = np.tile([[V_MAX / 2], [GUESS_STEER]], (1, N))
    x_bar = np.zeros((3, N + 1))
    x_bar[:, 0] = x0
    for k in range(N):
        x_bar[:, k + 1] = step(x_bar[:, k], u_bar[:, k])
    return x_bar, u_bar


def _obstacle_constraint(x_bar):
    """Linear constraint for "stay outside the rectangle".

    Outside a rectangle = left of it OR right of it OR ... (a union, so not convex).
    We pick ONE side from the guess trajectory, which makes it linear:
        pass above:  y_k >= YMAX      pass below:  y_k <= YMIN
    The constraint is only applied to the steps whose guess x lies next to the box
    (XMIN - LEAD <= x <= XMAX + LEAD); before and after that the car is free.
    Returns (sign, bound, steps): sign * y_k >= bound for k in steps, or None if no step is near the box.
    """
    steps = [k for k in range(1, N + 1) if XMIN - LEAD <= x_bar[0, k] <= XMAX + LEAD]
    if not steps:
        return None
    # How much does the guess violate each option? Take the side that needs the smaller correction.
    above = sum(max(0.0, YMAX - x_bar[1, k]) for k in steps)
    below = sum(max(0.0, x_bar[1, k] - YMIN) for k in steps)
    if above <= below:
        return 1.0, YMAX, steps        #  y_k >= YMAX
    return -1.0, -YMIN, steps          # -y_k >= -YMIN  <=>  y_k <= YMIN


def solve_mpc(x0, goal, x_bar, u_bar):
    x = cp.Variable((3, N + 1))
    u = cp.Variable((2, N))

    cost = 0
    constraints = [x[:, 0] == x0]
    for k in range(N):
        A, B, c = linearize(x_bar[:, k], u_bar[:, k])
        constraints += [x[:, k + 1] == A @ x[:, k] + B @ u[:, k] + c]
        constraints += [cp.abs(u[0, k]) <= V_MAX,
                        cp.abs(u[1, k]) <= DELTA_MAX]
        constraints += [cp.abs(u[1, k] - u_bar[1, k]) <= TRUST_DELTA]
        cost += cp.quad_form(x[:2, k] - goal, Q) + cp.quad_form(u[:, k], R)
    cost += cp.quad_form(x[:2, N] - goal, P)

    # Obstacle (lines 19-20), soft so the problem does not become infeasible
    obs = _obstacle_constraint(x_bar)
    if obs is not None:
        sign, bound, steps = obs
        slack = cp.Variable(len(steps), nonneg=True)
        for j, k in enumerate(steps):
            constraints += [sign * x[1, k] + slack[j] >= bound]
        cost += SLACK_WEIGHT * cp.sum(slack)

    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        return None, None
    return u.value, x.value


def shift(x_opt, u_opt):
    u_bar = np.hstack([u_opt[:, 1:], u_opt[:, -1:]])
    x_bar = np.hstack([x_opt[:, 1:], step(x_opt[:, -1], u_opt[:, -1])[:, None]])
    return x_bar, u_bar