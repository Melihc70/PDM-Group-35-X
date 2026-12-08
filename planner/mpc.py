"""MPC for the kinematic bicycle, now WITH obstacles and walls (stage 1, step 3 + obstacle avoidance).

Follows Algorithm 1 of the preliminary report (Appendix B), lines 7-28.
The obstacle constraints (lines 19-20) and the position box (line 21) are linearised, see below.

At every step the nonlinear model is linearised around a guess trajectory
(x_bar, u_bar), so the MPC problem is a QP (quadratic cost, linear constraints).
The problem is built once with cp.Parameters and only re-filled every step (much faster, see build_problem).
One addition to Algorithm 1: a trust region on the steering (see TRUST_DELTA).
No ROS imports here: the same file is used offline and in Gazebo.

Obstacle avoidance, linearised (keeps the problem a QP, no binary variables):
  For every predicted step k and every obstacle we take the guess position p_bar_k = x_bar[:2, k],
  find the closest point q on the obstacle, and require the plan to stay on the far side of the
  straight line through q, at least r_safe away from it:
        n^T (p_k - q) >= r_safe          (n = unit normal pointing from the obstacle to p_bar_k)
  For a CONVEX obstacle the whole obstacle lies behind that line, so any p_k that satisfies it is
  collision free (for the robot circle of radius r_safe). That is why polygons are replaced by their
  convex hull (safe side). Rectangles and circles are convex already.
  If the car's own position is not on the safe side of that line (or p_bar_k is inside the obstacle),
  the line seen from the car's position is used instead. Then standing still always satisfies every
  line (if the car is r_safe clear now), so the plan never has to cut through an obstacle.
  The world walls are the box  x_min + r_safe <= x_k <= x_max - r_safe  (same for y).
  These constraints are soft: every one has its own slack s >= 0 with a very high cost W_SLACK. Hard constraints
  would make the QP infeasible whenever the linearised model cannot avoid a small violation
  (for example right after a new obstacle message), and an infeasible QP stops the car.
  With W_SLACK = 1e4 the slack is only used when there is no other way.
"""
import numpy as np
import cvxpy as cp
from model import step, linearize, V_MAX, DELTA_MAX

N = 20                      # prediction horizon [steps] (N * DT = 2 s ahead)

# Weights of the cost (report eq. 9, Algorithm 1 line 15)
Q = np.diag([1.0, 1.0])     # position error: x and y are equally important
R = np.diag([0.1, 0.1])     # input effort: small, so it only smooths the inputs and does not slow the car much
P = 10 * Q                  # terminal cost: the end of the plan should be close to B (pulls the plan towards the goal)
W_SLACK = 1e4               # cost per metre of obstacle/wall violation (soft constraints, see above)

# Trust region (NOT in Algorithm 1): the linearised model is only accurate close to the guess.
# Without this, the plan jumped between -30 and +30 deg steering and its predictions were up to 4 m off
# the true model. With |delta_k - delta_bar_k| <= 5 deg the error stays below ~0.8 m.
TRUST_DELTA = np.deg2rad(5)


# ---------------------------------------------------------------- obstacles

def convex_hull(points):
    """Convex hull of 2D points, counter-clockwise, no repeated corners (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, np.asarray(points, dtype=float).tolist())))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def convex_obstacles(obstacles):
    """Obstacle dicts (json / goals.py format) -> convex obstacle dicts for the MPC.

    circle  -> unchanged
    rect    -> polygon with its 4 corners (counter-clockwise)
    polygon -> polygon of its convex hull (bigger than or equal to the polygon: safe side)
    """
    out = []
    for ob in obstacles:
        if ob['type'] == 'circle':
            out.append({'type': 'circle', 'center': np.asarray(ob['center'], dtype=float), 'radius': float(ob['radius'])})
            continue
        if ob['type'] == 'rect':
            l, w = ob['size'][0] / 2, ob['size'][1] / 2
            yaw = ob.get('yaw', 0.0)
            Rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            pts = np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) @ Rot.T + np.asarray(ob['center'], dtype=float)
        elif ob['type'] == 'polygon':
            pts = ob['points']
        else:
            raise ValueError(f"unknown obstacle type: {ob['type']}")
        out.append({'type': 'polygon', 'points': convex_hull(pts)})
    return out


def separating_line(p, ob):
    """Line between point p and a CONVEX obstacle: returns (n, q, d) such that the whole obstacle
    satisfies n^T (y - q) <= 0, and p is on the other side (n^T (p - q) = d > 0) when p is outside.
    n is a unit vector, q a point on the obstacle boundary, d the distance from p to the obstacle
    (d <= 0: p is inside, and the line is the nearest edge, which may be on the far side of the obstacle)."""
    if ob['type'] == 'circle':
        d = p - ob['center']
        dist = np.linalg.norm(d)
        n = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
        return n, ob['center'] + ob['radius'] * n, dist - ob['radius']

    poly = ob['points']                                             # convex, counter-clockwise
    if len(poly) < 3:                                               # degenerate (point / segment): treat as a segment
        poly = np.vstack([poly, poly[::-1]])
    best = None
    inside = True
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):              # every edge a -> b
        ab = b - a
        if ab @ ab < 1e-18:
            continue
        edge_n = np.array([ab[1], -ab[0]]) / np.linalg.norm(ab)     # outward normal (counter-clockwise polygon)
        if edge_n @ (p - a) > 0:
            inside = False
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
        q = a + t * ab                                              # closest point on this edge
        dist = np.linalg.norm(p - q)
        if best is None or dist < best[0]:
            best = (dist, q, edge_n)
    dist, q, edge_n = best
    if inside or dist < 1e-9:
        return edge_n, q, -dist                                     # p inside / on the edge: push out through the nearest edge
    return (p - q) / dist, q, dist                                  # p outside: normal from the closest point to p


# ---------------------------------------------------------------- MPC

def initial_guess(x0, v=V_MAX / 2):
    """Algorithm 1 lines 8-9: drive straight at half speed, rolled out with the nonlinear model.
    v = -V_MAX / 2 gives a reversing guess (used by the controller to get unstuck).
    Returns x_bar (3 x N+1) and u_bar (2 x N)."""
    u_bar = np.tile([[v], [0.0]], (1, N))             # u_k = (v, 0) for all k
    x_bar = np.zeros((3, N + 1))
    x_bar[:, 0] = x0
    for k in range(N):
        x_bar[:, k + 1] = step(x_bar[:, k], u_bar[:, k])
    return x_bar, u_bar


def build_problem(n_obs, walls):
    """Build the MPC problem (Algorithm 1 lines 14-21) ONCE, with cp.Parameters for everything that
    changes per step. Rebuilding the CVXPY problem every step took ~130 ms (no obstacles) to ~200 ms
    (8 obstacles), more than DT; with parameters CVXPY only re-fills the numbers, see solve_mpc.

    n_obs : number of obstacles (one built problem per obstacle count, cached in _problems)
    walls : True if the world box (line 21) is constrained
    """
    # ||Q_half (p - goal)||^2 = (p - goal)^T Q (p - goal). Same cost as quad_form, but CVXPY 1.9 does not
    # count quad_form(variable - parameter, Q) as DPP, and then it rebuilds everything at every solve.
    Q_half, P_half = np.linalg.cholesky(Q).T, np.linalg.cholesky(P).T
    x = cp.Variable((3, N + 1))     # x_0 ... x_N
    u = cp.Variable((2, N))         # u_0 ... u_{N-1}
    # slack of every obstacle/wall constraint at x_1 ... x_N: one per constraint, so that a violation that
    # cannot be avoided for one obstacle does not also allow violations of all other obstacles at that step
    s = cp.Variable((N, n_obs + 4), nonneg=True)
    par = {'x0': cp.Parameter(3), 'goal': cp.Parameter(2),
           'A': [cp.Parameter((3, 3)) for _ in range(N)], 'B': [cp.Parameter((3, 2)) for _ in range(N)],
           'c': [cp.Parameter(3) for _ in range(N)], 'delta_bar': cp.Parameter(N),
           'n': [[cp.Parameter(2) for _ in range(n_obs)] for _ in range(N)],    # obstacle line normal n
           'b': [[cp.Parameter() for _ in range(n_obs)] for _ in range(N)],     # n^T q + r_safe
           'lo': cp.Parameter(2), 'hi': cp.Parameter(2)}                       # walls, already moved in by r_safe

    cost = 0
    constraints = [x[:, 0] == par['x0']]                            # line 16: x_0 = x(t)
    for k in range(N):
        constraints += [x[:, k + 1] == par['A'][k] @ x[:, k] + par['B'][k] @ u[:, k] + par['c'][k]]  # line 17
        constraints += [cp.abs(u[0, k]) <= V_MAX,                   # line 18: |v_k| <= v_max
                        cp.abs(u[1, k]) <= DELTA_MAX]               #          |delta_k| <= delta_max
        constraints += [cp.abs(u[1, k] - par['delta_bar'][k]) <= TRUST_DELTA]   # trust region: stay near the guess
        p_k = x[:2, k]                                              # position part of the state
        cost += cp.sum_squares(Q_half @ (p_k - par['goal'])) + cp.quad_form(u[:, k], R)  # line 15: stage cost

        p_next = x[:2, k + 1]                                       # x_0 is fixed, so constrain x_1 ... x_N
        for j in range(n_obs):                                      # lines 19-20: obstacles, linearised (see top)
            constraints += [par['n'][k][j] @ p_next >= par['b'][k][j] - s[k, j]]
        if walls:                                                   # line 21: stay inside the walls
            constraints += [p_next >= par['lo'] - s[k, n_obs:n_obs + 2], p_next <= par['hi'] + s[k, n_obs + 2:]]
    cost += cp.sum_squares(P_half @ (x[:2, N] - par['goal']))      # line 15: terminal cost
    cost += W_SLACK * cp.sum(s)                                     # soft obstacle/wall constraints
    return cp.Problem(cp.Minimize(cost), constraints), x, u, par


_problems = {}                      # (n_obs, walls) -> built problem


def solve_mpc(x0, goal, x_bar, u_bar, obstacles=(), bounds=None, r_safe=0.0):
    """Solve the MPC problem once (Algorithm 1 lines 11-21).

    x0     : current state [x, y, theta]
    goal   : goal position B = [x_B, y_B]
    x_bar, u_bar : guess trajectory to linearise around (3 x N+1, 2 x N)
    obstacles : CONVEX obstacles, the output of convex_obstacles() (empty = no obstacle constraints)
    bounds : world [x_min, x_max, y_min, y_max] (None = no walls)
    r_safe : radius of the robot circle + safety margin [m]
    Returns the optimal inputs u (2 x N) and predicted states x (3 x N+1).
    Called with only the first four arguments it is the same MPC as before (no obstacles, no walls).
    """
    key = (len(obstacles), bounds is not None)
    if key not in _problems:
        _problems[key] = build_problem(*key)
    problem, x, u, par = _problems[key]

    par['x0'].value = np.asarray(x0, dtype=float)
    par['goal'].value = np.asarray(goal, dtype=float)
    par['delta_bar'].value = np.asarray(u_bar[1], dtype=float)
    p0 = np.asarray(x0[:2], dtype=float)
    lines_now = [separating_line(p0, ob)[:2] for ob in obstacles]   # lines seen from the car's position
    for k in range(N):
        A, B, c = linearize(x_bar[:, k], u_bar[:, k])               # lines 11-13: A_k, B_k, c_k
        par['A'][k].value, par['B'][k].value, par['c'][k].value = A, B, c
        for j, ob in enumerate(obstacles):                          # line through the closest point q of the obstacle
            n, q, d = separating_line(x_bar[:2, k + 1], ob)         # to the guess position at step k+1
            if d <= 0 or n @ (p0 - q) < r_safe:
                # Guess point inside the obstacle (its nearest edge can be on the FAR side), or a line that the
                # car itself is on the wrong side of (e.g. the guess passes a sharp corner on the other side).
                # Such a line would push the plan through the obstacle. Use the line seen from the car instead.
                n, q = lines_now[j]
            par['n'][k][j].value = n
            par['b'][k][j].value = n @ q + r_safe                   # n^T p >= n^T q + r_safe
    if bounds is not None:
        x_min, x_max, y_min, y_max = bounds
        par['lo'].value = np.array([x_min + r_safe, y_min + r_safe])
        par['hi'].value = np.array([x_max - r_safe, y_max - r_safe])

    # QP, so any QP solver works. We name Clarabel explicitly: otherwise CVXPY picks Gurobi (installed),
    # whose free pip licence refuses quadratic problems with more than 200 variables (ours has ~350 after CVXPY's reformulation).
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None, None
    if problem.status != cp.OPTIMAL:
        return None, None                                           # line 22: infeasible / failed
    return u.value, x.value


def shift(x_opt, u_opt):
    """Algorithm 1 lines 26-28: warm start for the next step.
    Drop the first step, repeat the last input, and extend the states with one model step."""
    u_bar = np.hstack([u_opt[:, 1:], u_opt[:, -1:]])                       # [u*_1 ... u*_{N-1}, u*_{N-1}]
    x_bar = np.hstack([x_opt[:, 1:], step(x_opt[:, -1], u_opt[:, -1])[:, None]])  # [x*_1 ... x*_N, f(x*_N, u*_{N-1})]
    return x_bar, u_bar
