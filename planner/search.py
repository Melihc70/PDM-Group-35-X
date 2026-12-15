from collections import deque
import os

import numpy as np
from scenarios import R, R_D, STAGES, point_polygon_distance

CELL = 0.1
NEIGHBOURS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def make_grid(scenario):
    xmin, xmax, ymin, ymax = scenario["room"]
    nx = int(round((xmax - xmin) / CELL))
    ny = int(round((ymax - ymin) / CELL))
    xs = xmin + CELL * (np.arange(nx) + 0.5)
    ys = ymin + CELL * (np.arange(ny) + 0.5)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = (X - xmin >= R) & (xmax - X >= R) & (Y - ymin >= R) & (ymax - Y >= R)
    for i in range(nx):
        for j in range(ny):
            if free[i, j]:
                centre = (X[i, j], Y[i, j])
                free[i, j] = all(point_polygon_distance(centre, obstacle) >= R
                                 for obstacle in scenario["obstacles"])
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


def nearest_frontier_path(free, start_cell, F):
    nx, ny = free.shape
    came_from = {start_cell: None}
    queue = deque([start_cell])
    while queue:
        cell = queue.popleft()
        if F[cell]:
            path = []
            while cell is not None:
                path.append(cell)
                cell = came_from[cell]
            return path[::-1]
        for di, dj in NEIGHBOURS:
            neighbour = (cell[0] + di, cell[1] + dj)
            inside = 0 <= neighbour[0] < nx and 0 <= neighbour[1] < ny
            if inside and free[neighbour] and neighbour not in came_from:
                came_from[neighbour] = cell
                queue.append(neighbour)
    return None


def search_point_robot(scenario):
    X, Y, free = make_grid(scenario)
    explored = np.zeros_like(free)
    target = np.array(scenario["target"])
    cell = cell_of(scenario["start"][:2], scenario)
    p = np.array([X[cell], Y[cell]])
    mark_explored(X, Y, explored, p)
    positions = [p]
    length = 0.0
    legs = 0
    found = False

    while True:
        if np.linalg.norm(p - target) <= R_D:
            found = True
            break
        path = nearest_frontier_path(free, cell, frontier(free, explored))
        if path is None:
            break
        legs += 1
        for cell in path[1:]:
            p = np.array([X[cell], Y[cell]])
            length += CELL
            mark_explored(X, Y, explored, p)
            positions.append(p)
            if np.linalg.norm(p - target) <= R_D:
                break

    explored_percent = 100 * (explored & free).sum() / free.sum()
    return found, length, explored_percent, legs, np.array(positions)


def print_start_of_seed0():
    scenario = STAGES["stage4"](0)
    X, Y, free = make_grid(scenario)
    explored = np.zeros_like(free)
    start_cell = cell_of(scenario["start"][:2], scenario)
    mark_explored(X, Y, explored, (X[start_cell], Y[start_cell]))
    start_frontier = frontier(free, explored)
    first_path = nearest_frontier_path(free, start_cell, start_frontier)
    explored_free = (explored & free).sum()
    print(f"stage4 seed 0: grid {free.shape[0]} x {free.shape[1]}, free cells {free.sum()}")
    print(f"  explored free cells at the start: {explored_free} ({100 * explored_free / free.sum():.1f} %)")
    print(f"  frontier cells at the start: {start_frontier.sum()}")
    print(f"  start cell {start_cell}, free: {bool(free[start_cell])}")
    print(f"  first BFS path: {len(first_path)} cells")
    return scenario, X, Y, free, start_frontier


def print_search_table():
    print("\nseed  found  path [m]  explored [%]  legs")
    lengths = []
    positions_of_seed = {}
    for seed in range(10):
        found, length, explored_percent, legs, positions = search_point_robot(STAGES["stage4"](seed))
        positions_of_seed[seed] = positions
        lengths.append(length)
        print(f"{seed:4d}  {str(found):5s}  {length:8.1f}  {explored_percent:12.0f}  {legs:4d}")
    print(f"mean path: {np.mean(lengths):.1f} m")
    return positions_of_seed[0]


def plot_search(scenario, X, Y, free, start_frontier, positions, filename):
    import matplotlib.pyplot as plt

    explored = np.zeros_like(free)
    for p in positions:
        mark_explored(X, Y, explored, p)
    xmin, xmax, ymin, ymax = scenario["room"]
    plt.figure(figsize=(7, 7))
    plt.imshow((explored & free).T, origin="lower", extent=(xmin, xmax, ymin, ymax),
               cmap="Greens", alpha=0.3, vmin=0, vmax=1)
    for obstacle in scenario["obstacles"]:
        plt.fill(*obstacle.vertices.T, color="red", alpha=0.5)
    plt.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k-")
    plt.plot(X[start_frontier], Y[start_frontier], "s", color="orange", markersize=3,
             label="frontier at the start")
    plt.plot(positions[:, 0], positions[:, 1], "b-", label="walked path")
    plt.plot(*scenario["start"][:2], "go", markersize=10, label="start")
    plt.plot(*scenario["target"], "r*", markersize=15, label="target")
    angles = np.linspace(0, 2 * np.pi, 100)
    end = positions[-1]
    plt.plot(end[0] + R_D * np.cos(angles), end[1] + R_D * np.sin(angles), "b--", label="R_D at the end")
    plt.axis("equal"); plt.grid(True); plt.legend(loc="upper right")
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(f"{scenario['name']}: nearest-frontier search (point robot), explored area shaded")
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120)
    print(f"plot saved to {path}")


if __name__ == "__main__":
    scenario, X, Y, free, start_frontier = print_start_of_seed0()
    positions = print_search_table()
    plot_search(scenario, X, Y, free, start_frontier, positions, "~/pdm_runs/search_stage4_seed0.png")
