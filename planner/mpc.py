import numpy as np
import cvxpy as cp
from model import step, linearize, V_MAX, DELTA_MAX, DT
from scenarios import R

# ---- settings ----
N = 20

Q = np.diag([1.0, 1.0])
R_U = np.diag([0.1, 0.1])
P = 10 * Q
REVERSE_WEIGHT = 0.3
A_MAX = 2.0

TRUST_DELTA = np.deg2rad(5)

LEAD = 0.20
SLACK_WEIGHT = 1e4
GUESS_STEER = np.deg2rad(3)
GUESS_ROUNDS = 10

V_LIN_MIN = 0.2


# ---- the guess: starting plan ----

def initial_guess(x0):
    u_bar = np.tile([[V_MAX], [GUESS_STEER]], (1, N))
    x_bar = np.zeros((3, N + 1))
    x_bar[:, 0] = x0
    for k in range(N):
        x_bar[:, k + 1] = step(x_bar[:, k], u_bar[:, k])
    return x_bar, u_bar


def keep_moving(u):
    u_bar = u.copy()
    slow = np.abs(u_bar[0]) < V_LIN_MIN
    u_bar[0, slow] = np.where(u_bar[0, slow] < 0, -V_LIN_MIN, V_LIN_MIN)
    return u_bar


def refine_guess(x0, goal, x_bar, u_bar, obstacles=(), room=None, v_prev=0.0, others=()):
    for _ in range(GUESS_ROUNDS):
        u_opt, x_opt = solve_mpc(x0, goal, x_bar, u_bar, obstacles, room, v_prev, others)
        if u_opt is None:
            break
        x_bar, u_bar = x_opt, keep_moving(u_opt)
    return x_bar, u_bar


# ---- lines around obstacles and other cars ----

def is_axis_aligned_rectangle(poly):
    edges = np.roll(poly.vertices, -1, axis=0) - poly.vertices
    return len(poly.vertices) == 4 and all(np.isclose(dx, 0) or np.isclose(dy, 0) for dx, dy in edges)


def _one_side(x_bar, poly):
    V = poly.vertices
    xmin, xmax = V[:, 0].min() - R, V[:, 0].max() + R
    ymin, ymax = V[:, 1].min() - R, V[:, 1].max() + R

    steps = [k for k in range(1, N + 1) if xmin - LEAD <= x_bar[0, k] <= xmax + LEAD]
    if not steps:
        return None
    above = sum(max(0.0, ymax - x_bar[1, k]) for k in steps)
    below = sum(max(0.0, x_bar[1, k] - ymin) for k in steps)
    if above <= below:
        return 1.0, ymax, steps
    return -1.0, -ymin, steps


def _closest_point(p, poly):
    V = poly.vertices
    best = None
    for f in range(len(V)):
        a, b = V[f], V[(f + 1) % len(V)]
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        q = a + t * (b - a)
        d = np.linalg.norm(p - q)
        if best is None or d < best[0]:
            best = (d, q, poly.normals[f])
    d, q, n_face = best
    if poly.contains(p) or d < 1e-9:
        return q, n_face
    return q, (p - q) / d


def _closest_point_lines(x0, x_bar, poly):
    p_now = np.asarray(x0[:2], dtype=float)
    q0, n0 = _closest_point(p_now, poly)
    normals, bounds = np.zeros((N, 2)), np.zeros(N)
    for k in range(1, N + 1):
        q, n = _closest_point(x_bar[:2, k], poly)
        if n @ (p_now - q) < R:
            q, n = q0, n0
        normals[k - 1], bounds[k - 1] = n, n @ q + R
    return normals, bounds


def _robot_lines(x_bar, other_plan):
    normals, bounds = np.zeros((N, 2)), np.zeros(N)
    for k in range(1, N + 1):
        q = other_plan[:, k]
        away = x_bar[:2, k] - q
        normal = away / max(np.linalg.norm(away), 1e-9)
        normals[k - 1], bounds[k - 1] = normal, normal @ q + 2 * R
    return normals, bounds


# ---- the optimisation problem, built once ----

_PROBLEMS = {}


def _build(n_obstacles):
    x = cp.Variable((3, N + 1))
    u = cp.Variable((2, N))
    par = {'x0': cp.Parameter(3), 'goal': cp.Parameter(2),
           'delta_bar': cp.Parameter(N),
           'v_prev': cp.Parameter(),
           'A': [cp.Parameter((3, 3)) for _ in range(N)],
           'B': [cp.Parameter((3, 2)) for _ in range(N)],
           'c': [cp.Parameter(3) for _ in range(N)],
           'normal': [cp.Parameter((N, 2)) for _ in range(n_obstacles)],
           'bound': [cp.Parameter(N) for _ in range(n_obstacles)]}

    sQ, sR, sP = np.sqrt(Q), np.sqrt(R_U), np.sqrt(P)
    cost = 0
    constraints = [x[:, 0] == par['x0']]
    for k in range(N):
        constraints += [x[:, k + 1] == par['A'][k] @ x[:, k] + par['B'][k] @ u[:, k] + par['c'][k]]
        constraints += [cp.abs(u[0, k]) <= V_MAX,
                        cp.abs(u[1, k]) <= DELTA_MAX]
        constraints += [cp.abs(u[1, k] - par['delta_bar'][k]) <= TRUST_DELTA]
        cost += cp.sum_squares(sQ @ (x[:2, k] - par['goal'])) + cp.sum_squares(sR @ u[:, k])
    cost += cp.sum_squares(sP @ (x[:2, N] - par['goal']))
    cost += REVERSE_WEIGHT * cp.sum(cp.pos(-u[0, :]))
    constraints += [cp.abs(u[0, 0] - par['v_prev']) <= A_MAX * DT,
                    cp.abs(cp.diff(u[0, :])) <= A_MAX * DT]

    for i in range(n_obstacles):
        slack = cp.Variable(N, nonneg=True)
        constraints += [cp.sum(cp.multiply(par['normal'][i], x[:2, 1:].T), axis=1) + slack >= par['bound'][i]]
        cost += SLACK_WEIGHT * cp.sum(slack)

    problem = cp.Problem(cp.Minimize(cost), constraints)
    assert problem.is_dpp(), "MPC problem is not DPP: CVXPY would recompile it every step (slow)"
    return problem, x, u, par


# ---- fill in the numbers and solve ----

def solve_mpc(x0, goal, x_bar, u_bar, obstacles=(), room=None, v_prev=0.0, others=()):
    walls = []
    if room is not None:
        xmin, xmax, ymin, ymax = room
        walls = [((1.0, 0.0), xmin + R), ((-1.0, 0.0), -xmax + R),
                 ((0.0, 1.0), ymin + R), ((0.0, -1.0), -ymax + R)]
    n_slots = len(obstacles) + len(walls) + len(others)
    if n_slots not in _PROBLEMS:
        _PROBLEMS[n_slots] = _build(n_slots)
    problem, x, u, par = _PROBLEMS[n_slots]

    par['x0'].value = np.asarray(x0, dtype=float)
    par['goal'].value = np.asarray(goal, dtype=float)
    par['delta_bar'].value = u_bar[1, :]
    par['v_prev'].value = float(v_prev)
    for k in range(N):
        A, B, c = linearize(x_bar[:, k], u_bar[:, k])
        par['A'][k].value, par['B'][k].value, par['c'][k].value = A, B, c
    for i, poly in enumerate(obstacles):
        if is_axis_aligned_rectangle(poly):
            normal, bound = np.zeros((N, 2)), np.full(N, -1000.0)
            obs = _one_side(x_bar, poly)
            if obs is not None:
                sgn, b, steps = obs
                for k in steps:
                    normal[k - 1], bound[k - 1] = (0.0, sgn), b
        else:
            normal, bound = _closest_point_lines(x0, x_bar, poly)
        par['normal'][i].value, par['bound'][i].value = normal, bound
    for i, (wall_normal, wall_bound) in enumerate(walls, start=len(obstacles)):
        par['normal'][i].value = np.tile(wall_normal, (N, 1))
        par['bound'][i].value = np.full(N, wall_bound)
    for i, other_plan in enumerate(others, start=len(obstacles) + len(walls)):
        par['normal'][i].value, par['bound'][i].value = _robot_lines(x_bar, other_plan)

    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        return None, None
    return u.value, x.value


# ---- the guess for the next tick ----

def shift(x_opt, u_opt):
    u_bar = keep_moving(np.hstack([u_opt[:, 1:], u_opt[:, -1:]]))
    x_bar = np.hstack([x_opt[:, 1:], step(x_opt[:, -1], u_opt[:, -1])[:, None]])
    return x_bar, u_bar
