"""MPC for the kinematic bicycle, WITH convex polygon obstacles (stages 1-3).

Follows Algorithm 1 of the preliminary report (Appendix B), lines 7-28,
with the obstacle constraints (lines 19-20), and the position box (line 21) as soft room walls when room is given.

At every step the nonlinear model is linearised around a guess trajectory
(x_bar, u_bar), so the MPC problem is a QP (quadratic cost, linear constraints).
Additions to Algorithm 1: a trust region on the steering (see TRUST_DELTA), and one soft half-plane
per obstacle per step instead of big-M:
  - axis-aligned rectangles (stages 1-2): "one side", pass above or below (see _obstacle_constraint);
  - every other convex polygon (stage 3): "closest-point lines" (see _obstacle_lines).
Both give the same form  normal_k . p_k + s_k >= bound_k, so solve_mpc fills in the same parameters.
Before the car moves, refine_guess() improves the first guess with a few solves (sequential convex programming).
The obstacles come from scenarios.py, the same room Gazebo loads.
No ROS imports here: the same file is used offline and in Gazebo.

Speed: the problem has the same shape every step, only the numbers change. So it is built ONCE with
cp.Parameter placeholders (CVXPY "DPP", Disciplined Parametrized Programming): CVXPY compiles it the first
time, and later solves only plug in new values (~5-10 ms instead of ~70 ms per step, mostly compiling).
Not on the slides; source: CVXPY documentation, Disciplined Parametrized Programming
(cvxpy.org/tutorial/dpp), Agrawal et al., NeurIPS 2019 (check before citing).
"""
import numpy as np
import cvxpy as cp
from model import step, linearize, V_MAX, DELTA_MAX, DT
from scenarios import R      # radius of the disc around the car [m]

N = 20                      # prediction horizon [steps] (N * DT = 2 s ahead)

# Weights of the cost (report eq. 9, Algorithm 1 line 15)
Q = np.diag([1.0, 1.0])     # position error: x and y are equally important
R_U = np.diag([0.1, 0.1])   # input effort: small, so it only smooths the inputs and does not slow the car much
P = 10 * Q                  # terminal cost: the end of the plan should be close to B (pulls the plan towards the goal)
REVERSE_WEIGHT = 0.3
A_MAX = 2.0

# Trust region (NOT in Algorithm 1): the linearised model is only accurate close to the guess.
# Without this, the plan jumped between -30 and +30 deg steering and its predictions were up to 4 m off
# the true model. With |delta_k - delta_bar_k| <= 5 deg the error stays below ~0.8 m.
TRUST_DELTA = np.deg2rad(5)

# Obstacles ("one side + soft constraint", see _obstacle_constraint)
LEAD = 0.20                  # also constrain steps up to LEAD before / after the inflated box in x [m],
                             # so the car is already on its side when it reaches the box
SLACK_WEIGHT = 1e4           # penalty on violating an obstacle constraint (soft constraint, MPC I p81-82)
GUESS_STEER = np.deg2rad(3)  # small initial steering offset: picks a side to pass on (+ = left/above)

# Smallest |v| used as LINEARISATION point (see shift). Only the linearisation point, not a limit on the car.
V_LIN_MIN = 0.2              # [m/s]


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


def refine_guess(x0, goal, x_bar, u_bar, obstacles=(), r=R, iterations=10, room=None, v_prev=0.0):
    """Before the car moves: solve the MPC a few times from the same state, each time linearising
    around the previous plan (sequential convex programming, L03 p90), so the first plan is not
    limited by a poor initial guess (the trust region allows only 5 deg per solve).
    Returns the improved guess x_bar, u_bar."""
    for _ in range(iterations):
        u_opt, x_opt = solve_mpc(x0, goal, x_bar, u_bar, obstacles, r, room, v_prev)
        if u_opt is None:
            break
        x_bar, u_bar = x_opt, u_opt.copy()
        slow = np.abs(u_bar[0]) < V_LIN_MIN          # same rule as shift(): never linearise at v = 0
        u_bar[0, slow] = np.where(u_bar[0, slow] < 0, -V_LIN_MIN, V_LIN_MIN)
    return x_bar, u_bar


def is_axis_aligned_rectangle(poly):
    """4 corners and every edge horizontal or vertical."""
    edges = np.roll(poly.vertices, -1, axis=0) - poly.vertices
    return len(poly.vertices) == 4 and all(np.isclose(dx, 0) or np.isclose(dy, 0) for dx, dy in edges)


# Which obstacle method is used when (decided in solve_mpc):
#   axis-aligned rectangle (stages 1-2) -> _obstacle_constraint ("one side": above or below)
#   any other convex polygon (stage 3)  -> _obstacle_lines ("closest-point lines")
def _obstacle_constraint(x_bar, poly, r):
    """Linear constraint for "stay outside the rectangle poly" (Algorithm 1 lines 19-20).
    Only for axis-aligned rectangles (see is_axis_aligned_rectangle).

    The box is inflated by the car radius r (Minkowski sum, MPC I p72), so P can be treated as a point.
    Outside a rectangle = left of it OR right of it OR above OR below (a union, so not convex).
    We pick ONE side from the guess trajectory, which makes it linear (one half-plane, MPC I p59-60):
        pass above:  y_k >= ymax      pass below:  y_k <= ymin
    The constraint is only applied to the steps whose guess x lies next to the box
    (xmin - LEAD <= x <= xmax + LEAD); before and after that the car is free.
    Limitation: "next to the box" is measured in x only, so this assumes the car passes the box moving in +x.
    Returns (sign, bound, steps): sign * y_k >= bound for k in steps, or None if no step is near the box.
    """
    V = poly.vertices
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


def _closest_point(p, poly):
    """Closest point q on the convex polygon poly to point p, and the unit normal n pointing from the
    polygon towards p. If p is inside the polygon, n is the normal of the nearest face (push out through it)."""
    V = poly.vertices
    best = None
    for f in range(len(V)):
        a, b = V[f], V[(f + 1) % len(V)]
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        q = a + t * (b - a)                                  # closest point on face f
        d = np.linalg.norm(p - q)
        if best is None or d < best[0]:
            best = (d, q, poly.normals[f])
    d, q, n_face = best
    if poly.contains(p) or d < 1e-9:
        return q, n_face
    return q, (p - q) / d


def _obstacle_lines(x0, x_bar, poly, r):
    """Linear constraint "stay outside poly" for every step k = 1..N (one half-plane, MPC I p59-65).
    Take the guess position p_bar_k, the closest point q on the obstacle and the normal n from q to p_bar_k.
    A convex obstacle lies completely behind the line through q with normal n, so  n . p_k >= n . q + r
    keeps the disc of radius r around P outside the obstacle. If the car itself is not on the safe side of
    that line (the guess is wrong), the line seen from the car's current position is used instead.
    Returns normals (N x 2) and bounds (N)."""
    p_now = np.asarray(x0[:2], dtype=float)
    q0, n0 = _closest_point(p_now, poly)
    normals, bounds = np.zeros((N, 2)), np.zeros(N)
    for k in range(1, N + 1):
        q, n = _closest_point(x_bar[:2, k], poly)
        if n @ (p_now - q) < r:                              # car not on the safe side: use the line seen from the car
            q, n = q0, n0
        normals[k - 1], bounds[k - 1] = n, n @ q + r
    return normals, bounds


# Built problems, one per number of obstacles (built on first use, see _build).
_PROBLEMS = {}


def _build(n_obstacles):
    """Build the MPC problem ONCE with cp.Parameter placeholders (Algorithm 1 lines 15-20).

    Everything that changes from step to step is a Parameter: x0, goal, the trust-region centre delta_bar,
    the linearised model A_k, B_k, c_k, and per obstacle the constraint  normal_k . p_k + s_k >= bound_k.
    Returns the problem, the variables x, u and a dict with the parameters.
    """
    x = cp.Variable((3, N + 1))                         # x_0 ... x_N
    u = cp.Variable((2, N))                             # u_0 ... u_{N-1}
    par = {'x0': cp.Parameter(3), 'goal': cp.Parameter(2),
           'delta_bar': cp.Parameter(N),                # trust-region centre: guess steering per step
           'v_prev': cp.Parameter(),
           'A': [cp.Parameter((3, 3)) for _ in range(N)],
           'B': [cp.Parameter((3, 2)) for _ in range(N)],
           'c': [cp.Parameter(3) for _ in range(N)],
           'normal': [cp.Parameter((N, 2)) for _ in range(n_obstacles)],   # one row per step; (0, 0) = not active
           'bound': [cp.Parameter(N) for _ in range(n_obstacles)]}

    # Cost (line 15). sum_squares(sqrt(Q) @ e) = e^T Q e because Q, R_U, P are diagonal. We use it instead of
    # quad_form(e, Q): quad_form with a Parameter inside (goal) is not DPP and would undo the speed-up.
    sQ, sR, sP = np.sqrt(Q), np.sqrt(R_U), np.sqrt(P)
    cost = 0
    constraints = [x[:, 0] == par['x0']]                                          # line 16: x_0 = x(t)
    for k in range(N):
        constraints += [x[:, k + 1] == par['A'][k] @ x[:, k] + par['B'][k] @ u[:, k] + par['c'][k]]  # line 17
        constraints += [cp.abs(u[0, k]) <= V_MAX,                                 # line 18: |v_k| <= v_max
                        cp.abs(u[1, k]) <= DELTA_MAX]                             #          |delta_k| <= delta_max
        constraints += [cp.abs(u[1, k] - par['delta_bar'][k]) <= TRUST_DELTA]     # trust region: stay near the guess
        cost += cp.sum_squares(sQ @ (x[:2, k] - par['goal'])) + cp.sum_squares(sR @ u[:, k])   # stage cost
    cost += cp.sum_squares(sP @ (x[:2, N] - par['goal']))                         # terminal cost
    cost += REVERSE_WEIGHT * cp.sum(cp.pos(-u[0, :]))
    constraints += [cp.abs(u[0, 0] - par['v_prev']) <= A_MAX * DT,
                    cp.abs(cp.diff(u[0, :])) <= A_MAX * DT]

    # Obstacles (lines 19-20). Soft: a slack s_k >= 0 may violate the constraint at a high price
    # (SLACK_WEIGHT), so the QP never becomes infeasible when the guess starts on the wrong side.
    # Step k = 1..N uses row k-1 of normal / bound:  normal_k . p_k + s_k >= bound_k  (all N steps in one line).
    for i in range(n_obstacles):
        slack = cp.Variable(N, nonneg=True)                                       # own slack variables per obstacle
        constraints += [cp.sum(cp.multiply(par['normal'][i], x[:2, 1:].T), axis=1) + slack >= par['bound'][i]]
        cost += SLACK_WEIGHT * cp.sum(slack)

    problem = cp.Problem(cp.Minimize(cost), constraints)
    assert problem.is_dpp(), "MPC problem is not DPP: CVXPY would recompile it every step (slow)"
    return problem, x, u, par


def solve_mpc(x0, goal, x_bar, u_bar, obstacles=(), r=R, room=None, v_prev=0.0):
    """Solve the MPC problem once (Algorithm 1 lines 11-21; the position box only when room is given).

    x0     : current state [x, y, theta]
    goal   : goal position B = [x_B, y_B]
    x_bar, u_bar : guess trajectory to linearise around (3 x N+1, 2 x N)
    obstacles : list of Polygon objects from scenarios.py (empty = no obstacles)
    r      : radius of the disc around the car; obstacles are inflated by it
    Returns the optimal inputs u (2 x N) and predicted states x (3 x N+1).
    """
    walls = []
    if room is not None:
        xmin, xmax, ymin, ymax = room
        walls = [((1.0, 0.0), xmin + r), ((-1.0, 0.0), -xmax + r),
                 ((0.0, 1.0), ymin + r), ((0.0, -1.0), -ymax + r)]
    n_slots = len(obstacles) + len(walls)
    if n_slots not in _PROBLEMS:
        _PROBLEMS[n_slots] = _build(n_slots)          # first call: build + compile once
    problem, x, u, par = _PROBLEMS[n_slots]

    # Fill in this step's numbers
    par['x0'].value = np.asarray(x0, dtype=float)
    par['goal'].value = np.asarray(goal, dtype=float)
    par['delta_bar'].value = u_bar[1, :]
    par['v_prev'].value = float(v_prev)
    for k in range(N):
        A, B, c = linearize(x_bar[:, k], u_bar[:, k])               # lines 11-13: A_k, B_k, c_k
        par['A'][k].value, par['B'][k].value, par['c'][k].value = A, B, c
    for i, poly in enumerate(obstacles):
        if is_axis_aligned_rectangle(poly):                         # stages 1-2: one side (above / below)
            normal, bound = np.zeros((N, 2)), np.full(N, -1000.0)   # inactive: 0 . p_k + s_k >= -1000
            obs = _obstacle_constraint(x_bar, poly, r)
            if obs is not None:                                     # this obstacle is near the plan
                sgn, b, steps = obs
                for k in steps:
                    normal[k - 1], bound[k - 1] = (0.0, sgn), b
        else:                                                       # other convex polygons: closest-point lines
            normal, bound = _obstacle_lines(x0, x_bar, poly, r)
        par['normal'][i].value, par['bound'][i].value = normal, bound
    for i, (wall_normal, wall_bound) in enumerate(walls, start=len(obstacles)):
        par['normal'][i].value = np.tile(wall_normal, (N, 1))
        par['bound'][i].value = np.full(N, wall_bound)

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
    # Only the linearisation point, not a limit on the car: linearising at v = 0 makes steering look useless
    # (d theta_dot / d delta = 0) and the MPC can get stuck standing still. So |v_bar| >= V_LIN_MIN,
    # keeping the sign (v_bar = 0 counts as forward). Not on the slides (own design choice).
    slow = np.abs(u_bar[0]) < V_LIN_MIN
    u_bar[0, slow] = np.where(u_bar[0, slow] < 0, -V_LIN_MIN, V_LIN_MIN)
    x_bar = np.hstack([x_opt[:, 1:], step(x_opt[:, -1], u_opt[:, -1])[:, None]])  # [x*_1 ... x*_N, f(x*_N, u*_{N-1})]
    return x_bar, u_bar
