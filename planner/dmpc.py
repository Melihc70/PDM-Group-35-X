import os

import numpy as np
from model import step, DT
from mpc import N, initial_guess, refine_guess, solve_mpc, shift
from scenarios import STAGES, R, R_D, GOAL_TOL, point_polygon_distance
from search import (make_grid, mark_explored, choose_route, follow_point, stalled, backup_point, wall_distance,
                    direction_changes, LOOKAHEAD, REACH, BACKUP_TICKS, T_MAX as SEARCH_T_MAX)

T_MAX = 30.0
CAR_COLORS = ["tab:blue", "tab:orange", "tab:purple", "tab:cyan"]


def standing_plan(x):
    return np.tile(x[:, None], (1, N + 1))


def run_dmpc(scenario, avoid=True):
    xs = [np.array(start, dtype=float) for start in scenario["starts"]]
    goals = [np.array(goal, dtype=float) for goal in scenario["goals"]]
    robots = range(len(xs))
    x_bars, u_bars = [], []
    for i in robots:
        others = [standing_plan(xs[j])[:2] for j in robots if j != i] if avoid else []
        x_bar, u_bar = initial_guess(xs[i])
        x_bar, u_bar = refine_guess(xs[i], goals[i], x_bar, u_bar, others=others)
        x_bars.append(x_bar)
        u_bars.append(u_bar)
    v_prevs = [0.0 for _ in robots]
    arrival = [None for _ in robots]
    vs = [[] for _ in robots]
    paths = [[x.copy()] for x in xs]
    closest = np.inf

    for t in range(int(round(T_MAX / DT))):
        for i in robots:
            if arrival[i] is None and np.linalg.norm(xs[i][:2] - goals[i]) <= GOAL_TOL:
                arrival[i] = t * DT
                x_bars[i] = standing_plan(xs[i])
        if all(a is not None for a in arrival):
            break

        shared_plans = [x_bar[:2].copy() for x_bar in x_bars]
        for i in robots:
            if arrival[i] is not None:
                continue
            others = [shared_plans[j] for j in robots if j != i] if avoid else []
            u_opt, x_opt = solve_mpc(xs[i], goals[i], x_bars[i], u_bars[i], others=others, v_prev=v_prevs[i])
            xs[i] = step(xs[i], u_opt[:, 0])
            v_prevs[i] = u_opt[0, 0]
            vs[i].append(u_opt[0, 0])
            x_bars[i], u_bars[i] = shift(x_opt, u_opt)

        for i in robots:
            paths[i].append(xs[i].copy())
        for i in robots:
            for j in robots:
                if i < j:
                    closest = min(closest, np.linalg.norm(xs[i][:2] - xs[j][:2]))

    changes = [direction_changes(v) for v in vs]
    return arrival, closest, changes, [np.array(p) for p in paths]


def search_with_dmpc(scenario, t_max=SEARCH_T_MAX):
    X, Y, free = make_grid(scenario)
    explored = np.zeros_like(free)
    obstacles = scenario["obstacles"]
    room = scenario["room"]
    target = np.array(scenario["target"])
    xs = [np.array(start, dtype=float) for start in scenario["starts"]]
    cars = range(len(xs))
    for x in xs:
        mark_explored(X, Y, explored, x[:2])
    paths = [None for _ in cars]
    x_bars = [None for _ in cars]
    u_bars = [None for _ in cars]
    v_prevs = [0.0 for _ in cars]
    recents = [[] for _ in cars]
    backup_lefts = [0 for _ in cars]
    backups = [0 for _ in cars]
    legs = [0 for _ in cars]
    vs = [[] for _ in cars]
    states = [[x.copy()] for x in xs]
    closest_car = np.inf
    closest_obstacle = min(point_polygon_distance(x[:2], obstacle) for x in xs for obstacle in obstacles)
    closest_wall = min(wall_distance(x[:2], room) for x in xs)
    found_by = None
    result = "TIMEOUT"

    t = 0
    while t < int(round(t_max / DT)):
        seeing = [i for i in cars if np.linalg.norm(xs[i][:2] - target) <= R_D]
        if seeing:
            found_by = seeing[0]
            result = "FOUND"
            break
        goals = []
        for i in cars:
            p = xs[i][:2]
            recents[i].append(p.copy())
            if backup_lefts[i] == 0 and stalled(recents[i]):
                backup_lefts[i] = BACKUP_TICKS
                backups[i] += 1
                recents[i] = []
            if backup_lefts[i] > 0:
                goals.append(backup_point(xs[i]))
                backup_lefts[i] -= 1
                continue
            if paths[i] is None or np.linalg.norm(p - paths[i][-1]) <= REACH:
                claimed = [paths[j][-1] for j in cars if j != i and paths[j] is not None]
                cells = choose_route(free, explored, X, Y, xs[i], scenario, REACH, claimed)
                if cells is None:
                    break
                paths[i] = np.array([(X[cell], Y[cell]) for cell in cells])
                legs[i] += 1
            goals.append(follow_point(paths[i], p, LOOKAHEAD))
        if len(goals) < len(xs):
            result = "NO FRONTIER"
            break

        if x_bars[0] is None:
            for i in cars:
                others = [standing_plan(xs[j])[:2] for j in cars if j != i]
                x_bars[i], u_bars[i] = initial_guess(xs[i])
                x_bars[i], u_bars[i] = refine_guess(xs[i], goals[i], x_bars[i], u_bars[i], obstacles, room=room,
                                                    v_prev=v_prevs[i], others=others)

        shared_plans = [x_bar[:2].copy() for x_bar in x_bars]
        for i in cars:
            others = [shared_plans[j] for j in cars if j != i]
            u_opt, x_opt = solve_mpc(xs[i], goals[i], x_bars[i], u_bars[i], obstacles, room=room,
                                     v_prev=v_prevs[i], others=others)
            if u_opt is None:
                u_opt, x_opt = np.zeros((2, N)), standing_plan(xs[i])
            xs[i] = step(xs[i], u_opt[:, 0])
            v_prevs[i] = u_opt[0, 0]
            vs[i].append(u_opt[0, 0])
            x_bars[i], u_bars[i] = shift(x_opt, u_opt)
            mark_explored(X, Y, explored, xs[i][:2])
            states[i].append(xs[i].copy())
            closest_obstacle = min(closest_obstacle,
                                   min(point_polygon_distance(xs[i][:2], obstacle) for obstacle in obstacles))
            closest_wall = min(closest_wall, wall_distance(xs[i][:2], room))
        for i in cars:
            for j in cars:
                if i < j:
                    closest_car = min(closest_car, np.linalg.norm(xs[i][:2] - xs[j][:2]))
        t += 1

    explored_percent = 100 * (explored & free).sum() / free.sum()
    return {"result": result, "time": t * DT, "found_by": found_by, "explored": explored_percent,
            "legs": legs, "backups": backups, "direction_changes": [direction_changes(v) for v in vs],
            "closest_car": closest_car, "closest_obstacle": closest_obstacle, "closest_wall": closest_wall,
            "states": [np.array(car_states) for car_states in states], "explored_map": explored & free}


def plot_dmpc(scenario, paths, filename, title):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 7))
    for i, path in enumerate(paths):
        plt.plot(path[:, 0], path[:, 1], "-", color=CAR_COLORS[i], label=f"car {i}")
        plt.plot(*scenario["starts"][i][:2], "o", color=CAR_COLORS[i], markersize=10)
        plt.plot(*scenario["goals"][i], "*", color=CAR_COLORS[i], markersize=15)
    plt.axis("equal"); plt.grid(True); plt.legend()
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(title)
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120)
    print(f"plot saved to {path}")


def plot_search_dmpc(scenario, paths, explored_map, filename, title):
    import matplotlib.pyplot as plt

    xmin, xmax, ymin, ymax = scenario["room"]
    plt.figure(figsize=(7, 7))
    plt.imshow(explored_map.T, origin="lower", extent=(xmin, xmax, ymin, ymax),
               cmap="Greens", alpha=0.3, vmin=0, vmax=1)
    for obstacle in scenario["obstacles"]:
        plt.fill(*obstacle.vertices.T, color="red", alpha=0.5)
    plt.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k-")
    for i, path in enumerate(paths):
        plt.plot(path[:, 0], path[:, 1], "-", color=CAR_COLORS[i], label=f"car {i}")
        plt.plot(*scenario["starts"][i][:2], "o", color=CAR_COLORS[i], markersize=10)
    plt.plot(*scenario["target"], "r*", markersize=15, label="target")
    angles = np.linspace(0, 2 * np.pi, 100)
    plt.plot(scenario["target"][0] + R_D * np.cos(angles), scenario["target"][1] + R_D * np.sin(angles), "r--",
             label="R_D around the target")
    plt.axis("equal"); plt.grid(True); plt.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(title)
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    print(f"plot saved to {path}")


def print_search_table(n_cars):
    print(f"\nstage6, {n_cars} car(s)")
    print("seed  result  time [s]  found by  explored [%]  legs  dir. changes  backups  closest car / obstacle / wall [m]")
    times = []
    for seed in range(10):
        run = search_with_dmpc(STAGES["stage6"](seed, n_cars=n_cars))
        times.append(run["time"])
        print(f"{seed:4d}  {run['result']:6s}  {run['time']:8.1f}  {str(run['found_by']):8s}  {run['explored']:12.0f}"
              f"  {sum(run['legs']):4d}  {sum(run['direction_changes']):12d}  {sum(run['backups']):7d}"
              f"  {run['closest_car']:.3f} / {run['closest_obstacle']:.3f} / {run['closest_wall']:.3f}")
        if seed == 0:
            plot_search_dmpc(STAGES["stage6"](seed, n_cars=n_cars), run["states"], run["explored_map"],
                             f"~/pdm_runs/stage6_seed0_{n_cars}cars.png",
                             f"stage6 seed 0, {n_cars} car(s): {run['result']} after {run['time']:.1f} s")
    print(f"mean time: {np.mean(times):.1f} s")


if __name__ == "__main__":
    scenario = STAGES["stage5"]()
    print("robot-robot constraint  arrival car 0 / car 1 [s]  closest distance [m]  direction changes")
    for avoid in (False, True):
        arrival, closest, changes, paths = run_dmpc(scenario, avoid)
        times = " / ".join("-" if a is None else f"{a:.1f}" for a in arrival)
        safe = "OK" if closest >= 2 * R else f"COLLISION RISK, < 2R = {2 * R} m"
        print(f"{str(avoid):22s}  {times:27s}  {closest:.4f} ({safe})  {changes}")
        plot_dmpc(scenario, paths, f"~/pdm_runs/stage5_dmpc_{'on' if avoid else 'off'}.png",
                  f"stage5: two cars, robot-robot constraint {'on' if avoid else 'off'}")
    for n_cars in (1, 2, 4):
        print_search_table(n_cars)
