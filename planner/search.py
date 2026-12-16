from collections import deque

import numpy as np
from scenarios import R, R_D
from obstacles import point_polygon_distance

CELL = 0.1
LOOKAHEAD = 1.0
REACH = 1.0
TURN_COST = 2.0
CLAIM_RADIUS = 3.0
NEIGHBOURS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


# ---- grid map ----

def make_grid(scenario):
    xmin, xmax, ymin, ymax = scenario["room"]
    nx = int(round((xmax - xmin) / CELL))
    ny = int(round((ymax - ymin) / CELL))
    xs = xmin + CELL * (np.arange(nx) + 0.5)
    ys = ymin + CELL * (np.arange(ny) + 0.5)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = (X - xmin >= R) & (xmax - X >= R) & (Y - ymin >= R) & (ymax - Y >= R)
    for obstacle in scenario["obstacles"]:
        low = obstacle.vertices.min(axis=0) - R
        high = obstacle.vertices.max(axis=0) + R
        near = free & (X >= low[0]) & (X <= high[0]) & (Y >= low[1]) & (Y <= high[1])
        for i, j in zip(*np.nonzero(near)):
            if point_polygon_distance((X[i, j], Y[i, j]), obstacle) < R:
                free[i, j] = False
    return X, Y, free


def cell_of(p, scenario):
    xmin, _, ymin, _ = scenario["room"]
    return int((p[0] - xmin) / CELL), int((p[1] - ymin) / CELL)


def mark_explored(X, Y, explored, p):
    explored |= (X - p[0]) ** 2 + (Y - p[1]) ** 2 <= R_D ** 2


def frontier(free, explored):
    unexplored = free & ~explored
    next_to_unexplored = np.zeros_like(free)
    next_to_unexplored[:-1, :] |= unexplored[1:, :]
    next_to_unexplored[1:, :] |= unexplored[:-1, :]
    next_to_unexplored[:, :-1] |= unexplored[:, 1:]
    next_to_unexplored[:, 1:] |= unexplored[:, :-1]
    return free & explored & next_to_unexplored


# ---- breadth-first search to a frontier ----

def path_to(cell, came_from):
    path = []
    while cell is not None:
        path.append(cell)
        cell = came_from[cell]
    return path[::-1]


def nearest_frontier_path(free, start_cell, F):
    nx, ny = free.shape
    came_from = {start_cell: None}
    queue = deque([start_cell])
    while queue:
        cell = queue.popleft()
        if F[cell]:
            return path_to(cell, came_from)
        for di, dj in NEIGHBOURS:
            neighbour = (cell[0] + di, cell[1] + dj)
            inside = 0 <= neighbour[0] < nx and 0 <= neighbour[1] < ny
            if inside and free[neighbour] and neighbour not in came_from:
                came_from[neighbour] = cell
                queue.append(neighbour)
    return None


def best_frontier_path(free, start_cell, F, X, Y, p, heading, min_distance):
    nx, ny = free.shape
    came_from = {start_cell: None}
    steps = {start_cell: 0}
    queue = deque([start_cell])
    nose = np.array([np.cos(heading), np.sin(heading)])
    best_cell = None
    best_score = np.inf
    while queue:
        cell = queue.popleft()
        if steps[cell] * CELL >= best_score:
            break
        if F[cell]:
            direction = np.array([X[cell] - p[0], Y[cell] - p[1]])
            distance = np.linalg.norm(direction)
            if distance >= min_distance:
                cos_angle = nose @ direction / distance
                score = steps[cell] * CELL + TURN_COST * (1 - cos_angle) / 2
                if score < best_score - 1e-12:
                    best_cell, best_score = cell, score
        for di, dj in NEIGHBOURS:
            neighbour = (cell[0] + di, cell[1] + dj)
            inside = 0 <= neighbour[0] < nx and 0 <= neighbour[1] < ny
            if inside and free[neighbour] and neighbour not in came_from:
                came_from[neighbour] = cell
                steps[neighbour] = steps[cell] + 1
                queue.append(neighbour)
    if best_cell is None:
        return None
    return path_to(best_cell, came_from)


# ---- route choice for a car ----

def choose_route(free, explored, X, Y, x, scenario, claimed=()):
    start_cell = cell_of(x[:2], scenario)
    F = frontier(free, explored)
    unclaimed = F.copy()
    for point in claimed:
        unclaimed &= (X - point[0]) ** 2 + (Y - point[1]) ** 2 > CLAIM_RADIUS ** 2
    if unclaimed.any():
        F = unclaimed
    cells = best_frontier_path(free, start_cell, F, X, Y, x[:2], heading=x[2], min_distance=REACH + 0.05)
    if cells is None:
        cells = nearest_frontier_path(free, start_cell, F)
    if cells is None:
        return None
    return np.array([(X[cell], Y[cell]) for cell in cells])


def random_route(free, X, Y, x, scenario, rng):
    start_cell = cell_of(x[:2], scenario)
    nx, ny = free.shape
    came_from = {start_cell: None}
    queue = deque([start_cell])
    while queue:
        cell = queue.popleft()
        for di, dj in NEIGHBOURS:
            neighbour = (cell[0] + di, cell[1] + dj)
            inside = 0 <= neighbour[0] < nx and 0 <= neighbour[1] < ny
            if inside and free[neighbour] and neighbour not in came_from:
                came_from[neighbour] = cell
                queue.append(neighbour)
    far_enough = [cell for cell in came_from
                  if np.hypot(X[cell] - x[0], Y[cell] - x[1]) >= REACH + 0.05]
    if not far_enough:
        return None
    cells = path_to(far_enough[rng.integers(len(far_enough))], came_from)
    return np.array([(X[cell], Y[cell]) for cell in cells])


def follow_point(route, p):
    distances = np.linalg.norm(route - p, axis=1)
    closest = int(np.argmin(distances))
    for k in range(len(route) - 1, closest - 1, -1):
        if distances[k] <= LOOKAHEAD:
            return route[k]
    return route[closest]


# ---- stage 4a: point robot on the grid ----

def search_point_robot(scenario):
    X, Y, free = make_grid(scenario)
    explored = np.zeros_like(free)
    target = np.array(scenario["target"])
    cell = cell_of(scenario["starts"][0][:2], scenario)
    p = np.array([X[cell], Y[cell]])
    mark_explored(X, Y, explored, p)
    positions = [p]
    legs = 0
    found = False

    while True:
        if np.linalg.norm(p - target) <= R_D:
            found = True
            break
        cells = nearest_frontier_path(free, cell, frontier(free, explored))
        if cells is None:
            break
        legs += 1
        for cell in cells[1:]:
            p = np.array([X[cell], Y[cell]])
            mark_explored(X, Y, explored, p)
            positions.append(p)
            if np.linalg.norm(p - target) <= R_D:
                break

    return {"result": "FOUND" if found else "NO FRONTIER", "path": np.array(positions), "legs": legs,
            "explored": 100 * (explored & free).sum() / free.sum(), "explored_map": explored & free}
