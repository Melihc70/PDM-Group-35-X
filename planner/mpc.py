"""MPC for the kinematic bicycle, WITH rectangular obstacles (stages 1-2).

Follows Algorithm 1 of the preliminary report (Appendix B), lines 7-28,
with the obstacle constraints (lines 19-20) but without the position box (line 21).

At every step the nonlinear model is linearised around a guess trajectory
(x_bar, u_bar), so the MPC problem is a QP (quadratic cost, linear constraints).
Additions to Algorithm 1: a trust region on the steering (see TRUST_DELTA), and
"one side + soft constraint" for each obstacle instead of big-M (see _obstacle_constraint).
The obstacles come from scenarios.py, the same room Gazebo loads.
No ROS imports here: the same file is used offline and in Gazebo.
"""
import numpy as np
import cvxpy as cp
from model import step, linearize, V_MAX, DELTA_MAX
from scenarios import R      # radius of the disc around the car [m]

N = 20                      # prediction horizon [steps] (N * DT = 2 s ahead)

# Weights of the cost (report eq. 9, Algorithm 1 line 15)
Q = np.diag([1.0, 1.0])     # position error: x and y are equally important
R_U = np.diag([0.1, 0.1])   # input effort: small, so it only smooths the inputs and does not slow the car much
P = 10 * Q                  # terminal cost: the end of the plan should be close to B (pulls the plan towards the goal)

# Trust region (NOT in Algorithm 1): the linearised model is only accurate close to the guess.
# Without this, the plan jumped between -30 and +30 deg steering and its predictions were up to 4 m off
# the true model. With |delta_k - delta_bar_k| <= 5 deg the error stays below ~0.8 m.
TRUST_DELTA = np.deg2rad(5)

# Obstacles ("one side + soft constraint", see _obstacle_constraint)
LEAD = 0.20                  # also constrain steps up to LEAD before / after the inflated box in x [m],
                             # so the car is already on its side when it reaches the box
SLACK_WEIGHT = 1e4           # penalty on violating an obstacle constraint (soft constraint, MPC I p81-82)
GUESS_STEER = np.deg2rad(3)  # small initial steering offset: picks a side to pass on (+ = left/above)


def initial_guess(x0):
    """Algorithm 1 lines 8-9: drive at full speed with a small steering offset (GUESS_STEER),
    rolled out with the nonlinear model. The offset makes the first guess pass the box on one side.
    Full speed, not V_MAX/2: with the half-speed guess the plan stops short of the block, so the block
    constraint (judged from the guess) switched on/off every step and the car jerked forward/back 4 times at the start.
    Returns x_bar (3 x N+1) and u_bar (2 x N)."""
    u_bar = np.tile([[V_MAX], [GUESS_STEER]], (1, N))       # u_k = (V_MAX, GUESS_STEER) for all k
    x_bar = np.zeros((3, N + 1))
    x_bar[:, 0] = x0
    for k in range(N):
        x_bar[:, k + 1] = step(x_bar[:, k], u_bar[:, k])
    return x_bar, u_bar


def _obstacle_constraint(x_bar, poly, r):
    """Linear constraint for "stay outside the rectangle poly" (Algorithm 1 lines 19-20).

    The box is inflated by the car radius r (Minkowski sum, MPC I p72), so P can be treated as a point.
    Outside a rectangle = left of it OR right of it OR above OR below (a union, so not convex).
    We pick ONE side from the guess trajectory, which makes it linear (one half-plane, MPC I p59-60):
        pass above:  y_k >= ymax      pass below:  y_k <= ymin
    The constraint is only applied to the steps whose guess x lies next to the box
    (xmin - LEAD <= x <= xmax + LEAD); before and after that the car is free.
    Limitation: "next to the box" is measured in x only, so this assumes the car passes the box moving in +x.
    Returns (sign, bound, steps): sign * y_k >= bound for k in steps, or None if no step is near the box.
    """
    # This method only works for axis-aligned rectangles: 4 corners, every edge horizontal or vertical.
    V = poly.vertices
    edges = np.roll(V, -1, axis=0) - V
    axis_aligned = all(np.isclose(dx, 0) or np.isclose(dy, 0) for dx, dy in edges)
    if len(V) != 4 or not axis_aligned:
        raise ValueError("one-side method only supports axis-aligned rectangles; "
                         "stage 3+ needs the team's obstacle method")

    # inflated box [xmin, xmax] x [ymin, ymax]
    xmin, xmax = V[:, 0].min() - r, V[:, 0].max() + r
    ymin, ymax = V[:, 1].min() - r, V[:, 1].max() + r

    steps = [k for k in range(1, N + 1) if xmin - LEAD <= x_bar[0, k] <= xmax + LEAD]
    if not steps:
        return None
    # How much does the guess violate each option? Take the side that needs the smaller correction.
    above = sum(max(0.0, ymax - x_bar[1, k]) for k in steps)
    below = sum(max(0.0, x_bar[1, k] - ymin) for k in steps)
    if above <= below:
        return 1.0, ymax, steps        #  y_k >= ymax
    return -1.0, -ymin, steps          # -y_k >= -ymin  <=>  y_k <= ymin


def solve_mpc(x0, goal, x_bar, u_bar, obstacles=(), r=R):
    """Solve the MPC problem once (Algorithm 1 lines 11-21, without the position box).

    x0     : current state [x, y, theta]
    goal   : goal position B = [x_B, y_B]
    x_bar, u_bar : guess trajectory to linearise around (3 x N+1, 2 x N)
    obstacles : list of Polygon objects from scenarios.py (empty = no obstacles)
    r      : radius of the disc around the car; obstacles are inflated by it
    Returns the optimal inputs u (2 x N) and predicted states x (3 x N+1).
    """
    x = cp.Variable((3, N + 1))     # x_0 ... x_N
    u = cp.Variable((2, N))         # u_0 ... u_{N-1}

    cost = 0
    constraints = [x[:, 0] == x0]                                  # line 16: x_0 = x(t)
    for k in range(N):
        A, B, c = linearize(x_bar[:, k], u_bar[:, k])               # lines 11-13: A_k, B_k, c_k
        constraints += [x[:, k + 1] == A @ x[:, k] + B @ u[:, k] + c]   # line 17: linearised model
        constraints += [cp.abs(u[0, k]) <= V_MAX,                   # line 18: |v_k| <= v_max
                        cp.abs(u[1, k]) <= DELTA_MAX]               #          |delta_k| <= delta_max
        constraints += [cp.abs(u[1, k] - u_bar[1, k]) <= TRUST_DELTA]   # trust region: stay near the guess
        p_k = x[:2, k]                                              # position part of the state
        cost += cp.quad_form(p_k - goal, Q) + cp.quad_form(u[:, k], R_U)  # line 15: stage cost
    cost += cp.quad_form(x[:2, N] - goal, P)                        # line 15: terminal cost

    # Obstacles (lines 19-20). Soft: a slack s_k >= 0 may violate the constraint at a high price
    # (SLACK_WEIGHT), so the QP never becomes infeasible when the guess starts on the wrong side.
    for poly in obstacles:
        obs = _obstacle_constraint(x_bar, poly, r)
        if obs is None:
            continue                                                # this obstacle is not near the plan
        sign, bound, steps = obs
        slack = cp.Variable(len(steps), nonneg=True)                # own slack variables per obstacle
        for j, k in enumerate(steps):
            constraints += [sign * x[1, k] + slack[j] >= bound]
        cost += SLACK_WEIGHT * cp.sum(slack)

    problem = cp.Problem(cp.Minimize(cost), constraints)
    # QP, so any QP solver works. We name Clarabel explicitly: otherwise CVXPY picks Gurobi (installed),
    # whose free pip licence refuses quadratic problems with more than 200 variables (ours has ~350 after CVXPY's reformulation).
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        return None, None                                           # line 22: infeasible / failed
    return u.value, x.value


def shift(x_opt, u_opt):
    """Algorithm 1 lines 26-28: warm start for the next step.
    Drop the first step, repeat the last input, and extend the states with one model step."""
    u_bar = np.hstack([u_opt[:, 1:], u_opt[:, -1:]])                       # [u*_1 ... u*_{N-1}, u*_{N-1}]
    x_bar = np.hstack([x_opt[:, 1:], step(x_opt[:, -1], u_opt[:, -1])[:, None]])  # [x*_1 ... x*_N, f(x*_N, u*_{N-1})]
    return x_bar, u_bar
