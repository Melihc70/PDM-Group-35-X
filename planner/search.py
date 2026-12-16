from collections import deque
import os
import time

import numpy as np
from model import step, DT
from mpc import initial_guess, refine_guess, solve_mpc, shift
from scenarios import R, R_D, STAGES, point_polygon_distance

CELL = 0.1
LOOKAHEAD = 1.0
REACH = 1.0
TURN_COST = 2.0
CLAIM_RADIUS = 3.0
T_MAX = 120.0
STALL_TICKS = 20
STALL_DISTANCE = 0.05
BACKUP_TICKS = 10
BACKUP_DISTANCE = 1.0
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
    path = []
    cell = best_cell
    while cell is not None:
        path.append(cell)
        cell = came_from[cell]
    return path[::-1]


def choose_route(free, explored, X, Y, x, scenario, reach, claimed=()):
    start_cell = cell_of(x[:2], scenario)
    F = frontier(free, explored)
    unclaimed = F.copy()
    for point in claimed:
        unclaimed &= (X - point[0]) ** 2 + (Y - point[1]) ** 2 > CLAIM_RADIUS ** 2
    if unclaimed.any():
        F = unclaimed
    cells = best_frontier_path(free, start_cell, F, X, Y, x[:2], heading=x[2], min_distance=reach + 0.05)
    if cells is None:
        cells = nearest_frontier_path(free, start_cell, F)
    return cells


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


def follow_point(path_xy, p, lookahead):
    distances = np.linalg.norm(path_xy - p, axis=1)
    closest = int(np.argmin(distances))
    for k in range(len(path_xy) - 1, closest - 1, -1):
        if distances[k] <= lookahead:
            return path_xy[k]
    return path_xy[closest]


def stalled(positions):
    if len(positions) < STALL_TICKS:
        return False
    recent = np.array(positions[-STALL_TICKS:])
    return np.max(np.linalg.norm(recent - recent[-1], axis=1)) < STALL_DISTANCE


def backup_point(x):
    return x[:2] - BACKUP_DISTANCE * np.array([np.cos(x[2]), np.sin(x[2])])


def direction_changes(vs):
    vs = np.array(vs)
    signs = np.sign(vs[np.abs(vs) > 5e-4])
    return int(np.sum(signs[1:] != signs[:-1]))


def wall_distance(p, room):
    xmin, xmax, ymin, ymax = room
    return min(p[0] - xmin, xmax - p[0], p[1] - ymin, ymax - p[1])


def search_with_mpc(scenario, lookahead=LOOKAHEAD, reach=REACH, t_max=T_MAX):
    X, Y, free = make_grid(scenario)
    explored = np.zeros_like(free)
    obstacles = scenario["obstacles"]
    room = scenario["room"]
    target = np.array(scenario["target"])
    x = np.array(scenario["start"], dtype=float)
    mark_explored(X, Y, explored, x[:2])
    path = None
    x_bar = u_bar = None
    v_prev = 0.0
    found = False
    legs = 0
    length = 0.0
    closest_obstacle = min(point_polygon_distance(x[:2], obstacle) for obstacle in obstacles)
    closest_wall = wall_distance(x[:2], room)
    vs, solve_times, states = [], [], [x.copy()]
    recent = []
    backup_left = 0
    backups = 0

    t = 0
    while t < int(round(t_max / DT)):
        p = x[:2]
        if np.linalg.norm(p - target) <= R_D:
            found = True
            break
        recent.append(p.copy())
        if backup_left == 0 and stalled(recent):
            backup_left = BACKUP_TICKS
            backups += 1
            recent = []
        if backup_left > 0:
            goal = backup_point(x)
            backup_left -= 1
        else:
            if path is None or np.linalg.norm(p - path[-1]) <= reach:
                cells = choose_route(free, explored, X, Y, x, scenario, reach)
                if cells is None:
                    break
                path = np.array([(X[cell], Y[cell]) for cell in cells])
                legs += 1
            goal = follow_point(path, p, lookahead)
        if x_bar is None:
            x_bar, u_bar = initial_guess(x)
            x_bar, u_bar = refine_guess(x, goal, x_bar, u_bar, obstacles, room=room, v_prev=v_prev)
        start_time = time.perf_counter()
        u_opt, x_opt = solve_mpc(x, goal, x_bar, u_bar, obstacles, room=room, v_prev=v_prev)
        solve_times.append(time.perf_counter() - start_time)
        if u_opt is None:
            break
        new_x = step(x, u_opt[:, 0])
        v_prev = u_opt[0, 0]
        length += np.linalg.norm(new_x[:2] - x[:2])
        x = new_x
        x_bar, u_bar = shift(x_opt, u_opt)
        mark_explored(X, Y, explored, x[:2])
        closest_obstacle = min(closest_obstacle,
                               min(point_polygon_distance(x[:2], obstacle) for obstacle in obstacles))
        closest_wall = min(closest_wall, wall_distance(x[:2], room))
        vs.append(u_opt[0, 0])
        states.append(x.copy())
        t += 1

    return (found, t * DT, length, legs, closest_obstacle, closest_wall, direction_changes(vs),
            np.mean(solve_times), np.max(solve_times), backups, np.array(states))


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


def plot_search(scenario, X, Y, free, start_frontier, positions, filename, title):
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
    plt.title(title)
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120)
    print(f"plot saved to {path}")


def print_mpc_table():
    print("\nMPC follows the frontier path")
    print("seed  found  time [s]  length [m]  legs  dir. changes  closest obstacle [m]  closest wall [m]"
          "  solve mean / max [ms]  backups")
    times = []
    all_solve_means = []
    all_solve_maxes = []
    states_of_seed = {}
    for seed in range(10):
        (found, duration, length, legs, closest_obstacle, closest_wall, changes,
         solve_mean, solve_max, backups, states) = search_with_mpc(STAGES["stage4"](seed))
        states_of_seed[seed] = states
        times.append(duration)
        all_solve_means.append(solve_mean)
        all_solve_maxes.append(solve_max)
        print(f"{seed:4d}  {str(found):5s}  {duration:8.1f}  {length:10.1f}  {legs:4d}  {changes:12d}"
              f"  {closest_obstacle:19.3f}  {closest_wall:16.3f}  {1000 * solve_mean:9.1f} / {1000 * solve_max:5.1f}  {backups:7d}")
    print(f"mean time: {np.mean(times):.1f} s, solve mean {1000 * np.mean(all_solve_means):.1f} ms, "
          f"max {1000 * np.max(all_solve_maxes):.1f} ms")
    return states_of_seed[0]


def plot_mpc_search(scenario, states, filename):
    import matplotlib.pyplot as plt

    xmin, xmax, ymin, ymax = scenario["room"]
    plt.figure(figsize=(7, 7))
    for obstacle in scenario["obstacles"]:
        plt.fill(*obstacle.vertices.T, color="red", alpha=0.5)
    plt.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k-")
    plt.plot(states[:, 0], states[:, 1], "b-", label="driven path of P")
    plt.plot(*scenario["start"][:2], "go", markersize=10, label="start")
    plt.plot(*scenario["target"], "r*", markersize=15, label="target")
    angles = np.linspace(0, 2 * np.pi, 100)
    end = states[-1]
    plt.plot(end[0] + R_D * np.cos(angles), end[1] + R_D * np.sin(angles), "b--", label="R_D at the end")
    plt.axis("equal"); plt.grid(True); plt.legend(loc="upper right")
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(f"{scenario['name']}: MPC follows the nearest-frontier path")
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120)
    print(f"plot saved to {path}")


if __name__ == "__main__":
    scenario, X, Y, free, start_frontier = print_start_of_seed0()
    positions = print_search_table()
    plot_search(scenario, X, Y, free, start_frontier, positions, "~/pdm_runs/search_stage4_seed0.png",
                f"{scenario['name']}: nearest-frontier search (point robot), explored area shaded")
    states = print_mpc_table()
    plot_mpc_search(scenario, states, "~/pdm_runs/search_mpc_stage4_seed0.png")
