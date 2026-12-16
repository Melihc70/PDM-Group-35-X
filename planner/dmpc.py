import os

import numpy as np
from model import step, DT
from mpc import N, initial_guess, refine_guess, solve_mpc, shift
from scenarios import STAGES, R, GOAL_TOL
from search import direction_changes

T_MAX = 30.0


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


def plot_dmpc(scenario, paths, filename, title):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 7))
    for i, path in enumerate(paths):
        line, = plt.plot(path[:, 0], path[:, 1], "-", label=f"car {i}")
        plt.plot(*scenario["starts"][i][:2], "o", color=line.get_color(), markersize=10)
        plt.plot(*scenario["goals"][i], "*", color=line.get_color(), markersize=15)
    plt.axis("equal"); plt.grid(True); plt.legend()
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(title)
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120)
    print(f"plot saved to {path}")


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
