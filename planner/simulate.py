import sys
import time

import numpy as np
from model import step, DT
from scenarios import make_scenario, stage6, large
from fleet import Fleet
from search import search_point_robot
from results import metrics, plot_run

SOLVE_DELAY = (0.055, 0.105)
SEEDS = range(10)


# ---- closed loop with the model as the real car ----

def simulate(scenario, avoid=True, solve_delay=False, compensate=False, explore="frontier"):
    fleet = Fleet(scenario, avoid, explore)
    xs = [np.array(start, dtype=float) for start in scenario["starts"]]
    sent = [np.zeros(2) for _ in fleet.cars]
    delays = [DT / 2 for _ in fleet.cars]
    rng = np.random.default_rng(0)
    paths = [[x.copy()] for x in xs]
    vs = [[] for _ in fleet.cars]
    tick_times = []

    k = 0
    while True:
        t = k * DT
        x_plans = [step(xs[i], sent[i], dt=min(delays[i], DT)) for i in fleet.cars] if compensate else xs
        start = time.perf_counter()
        result = fleet.update(t, xs, x_plans)
        tick_times.append(time.perf_counter() - start)
        if result is not None:
            break
        for i in fleet.cars:
            command = fleet.commands[i]
            if solve_delay:
                delays[i] = min(rng.uniform(*SOLVE_DELAY), DT)
                xs[i] = step(step(xs[i], sent[i], dt=delays[i]), command, dt=DT - delays[i])
            else:
                xs[i] = step(xs[i], command)
            sent[i] = command
            vs[i].append(command[0])
            paths[i].append(xs[i].copy())
        k += 1

    paths = [np.array(path) for path in paths]
    run = {"result": result, "time": t, "paths": paths, "backups": fleet.backups, "legs": fleet.legs,
           "tick_times": tick_times, "explored": None, "explored_map": None}
    if fleet.search_mode:
        run["explored_map"] = fleet.explored & fleet.free
        run["explored"] = 100 * run["explored_map"].sum() / fleet.free.sum()
    run.update(metrics(scenario, paths, vs))
    return run


# ---- reference tables ----

HEADER = ("run                           result          time [s]  explored [%]  legs  dir. changes  backups"
          "  closest car / obstacle / wall [m]  tick mean / max [ms]")


def distance_text(d):
    return "-" if np.isinf(d) else f"{d:.4f}"


def print_row(label, run):
    explored = "-" if run["explored"] is None else f"{run['explored']:.0f}"
    closest = " / ".join(distance_text(run[key]) for key in ("closest_car", "closest_obstacle", "closest_wall"))
    print(f"{label:28s}  {run['result']:14s}  {run['time']:8.1f}  {explored:>12s}  {sum(run['legs']):4d}"
          f"  {sum(run['direction_changes']):12d}  {sum(run['backups']):7d}  {closest:>34s}"
          f"  {1e3 * np.mean(run['tick_times']):9.1f} / {1e3 * np.max(run['tick_times']):5.1f}")


def table(title, runs):
    print(f"\n{title}\n{HEADER}")
    times = []
    for label, scenario, options, plot_name in runs:
        run = simulate(scenario, **options)
        times.append(run["time"])
        print_row(label, run)
        if plot_name:
            plot_run(scenario, run["paths"], f"~/pdm_runs/{plot_name}.png", f"{label}: {run['result']}",
                     run["explored_map"])
    print(f"mean time: {np.mean(times):.1f} s")


def stages_1_to_3():
    table("stages 1-3: one car to a fixed goal", [
        ("stage1", make_scenario("stage1"), {}, "stage1_offline"),
        ("stage1 delay", make_scenario("stage1"), {"solve_delay": True}, None),
        ("stage1 delay + compensation", make_scenario("stage1"), {"solve_delay": True, "compensate": True}, None),
        ("stage2", make_scenario("stage2"), {}, "stage2_offline")])
    table("stage 3: random obstacles", [
        (f"stage3 seed {seed}", make_scenario("stage3", seed), {}, "stage3_seed0_offline" if seed == 0 else None)
        for seed in SEEDS])


def stage_4():
    print("\nstage 4a: point robot on the grid (nearest frontier)")
    print("seed  result       path [m]  explored [%]  legs")
    for seed in SEEDS:
        scenario = make_scenario("stage4", seed)
        run = search_point_robot(scenario)
        length = np.sum(np.linalg.norm(np.diff(run["path"], axis=0), axis=1))
        print(f"{seed:4d}  {run['result']:11s}  {length:8.1f}  {run['explored']:12.0f}  {run['legs']:4d}")
        if seed == 0:
            plot_run(scenario, [run["path"]], "~/pdm_runs/stage4_seed0_point_robot.png",
                     "stage4 seed 0: point robot", run["explored_map"])
    table("stage 4b: one car searches (frontiers + MPC)", [
        (f"stage4 seed {seed}", make_scenario("stage4", seed), {}, "stage4_seed0_offline" if seed == 0 else None)
        for seed in SEEDS])


def stage_5():
    table("stage 5: two cars, distributed MPC", [
        ("stage5 without constraint", make_scenario("stage5"), {"avoid": False}, "stage5_without_constraint"),
        ("stage5", make_scenario("stage5"), {}, "stage5_offline")])


def stage_6():
    for n_cars in (1, 2, 4):
        table(f"stage 6: {n_cars} car(s) search together", [
            (f"stage6 seed {seed}", stage6(seed, n_cars), {}, f"stage6_seed0_{n_cars}cars_offline" if seed == 0 else None)
            for seed in SEEDS])


def baseline():
    for label, n_cars, explore in [("MPC + random walk", 1, "random"), ("MPC + frontier", 1, "frontier"),
                                   ("DMPC + random walk", 4, "random"), ("DMPC + frontier", 4, "frontier")]:
        table(f"{label}, {n_cars} car(s), stage 6 rooms", [
            (f"seed {seed}", stage6(seed, n_cars), {"explore": explore},
             f"stage6_seed0_{n_cars}cars_{explore}_offline" if seed == 0 else None)
            for seed in SEEDS])


def large_room():
    for label, n_cars, explore in [("MPC + random walk", 1, "random"), ("MPC + frontier", 1, "frontier"),
                                   ("DMPC + random walk", 4, "random"), ("DMPC + frontier", 4, "frontier")]:
        table(f"{label}, {n_cars} car(s), large rooms (20 x 20 m, 30 obstacles)", [
            (f"seed {seed}", large(seed, n_cars), {"explore": explore},
             f"large_seed0_{n_cars}cars_{explore}_offline" if seed == 0 else None)
            for seed in SEEDS])


PARTS = {"stage1-3": stages_1_to_3, "stage4": stage_4, "stage5": stage_5, "stage6": stage_6, "baseline": baseline, "large": large_room}

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
