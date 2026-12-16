import time
import numpy as np
import matplotlib.pyplot as plt
from model import step, DT
from mpc import initial_guess, refine_guess, solve_mpc, shift
from scenarios import STAGES, R, GOAL_TOL, point_polygon_distance
from search import stalled, backup_point, BACKUP_TICKS

T_MAX = 30.0
SOLVE_DELAY = (0.055, 0.105)


def run(start, goal, obstacles, solve_delay=False, compensate=False):
    rng = np.random.default_rng(0)
    x = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)
    u_sent = np.zeros(2)
    expected_solve = DT / 2
    x_bar, u_bar = None, None
    states, plans, solve_times, vs = [x.copy()], [], [], []
    recent = []
    backup_left = 0

    for t in range(int(T_MAX / DT)):
        recent.append(x[:2].copy())
        if backup_left == 0 and stalled(recent):
            backup_left = BACKUP_TICKS
            recent = []
        mpc_goal = goal
        if backup_left > 0:
            mpc_goal = backup_point(x)
            backup_left -= 1
        x_plan = x
        if compensate:
            x_plan = step(x, u_sent, dt=min(expected_solve, DT))
        if x_bar is None:
            x_bar, u_bar = initial_guess(x_plan)
            x_bar, u_bar = refine_guess(x_plan, mpc_goal, x_bar, u_bar, obstacles, v_prev=u_sent[0])
        t0 = time.perf_counter()
        u_opt, x_opt = solve_mpc(x_plan, mpc_goal, x_bar, u_bar, obstacles, v_prev=u_sent[0])
        solve_times.append(time.perf_counter() - t0)
        if u_opt is None:
            print(f"  step {t}: MPC failed, stop")
            break
        plans.append(x_opt)

        if solve_delay:
            d = min(rng.uniform(*SOLVE_DELAY), DT)
            x = step(x, u_sent, dt=d)
            x = step(x, u_opt[:, 0], dt=DT - d)
            expected_solve = d
        else:
            x = step(x, u_opt[:, 0])
        u_sent = u_opt[:, 0]
        vs.append(u_sent[0])
        states.append(x.copy())
        x_bar, u_bar = shift(x_opt, u_opt)

        if np.linalg.norm(x[:2] - goal) <= GOAL_TOL:
            break
    return np.array(states), plans, solve_times, np.array(vs)


def direction_changes(vs):
    signs = np.sign(vs[np.abs(vs) > 5e-4])
    return int(np.sum(signs[1:] != signs[:-1]))


def report_and_plot(name, start, goal, obstacles, solve_delay=False, compensate=False):
    states, plans, solve_times, vs = run(start, goal, obstacles, solve_delay, compensate)
    reached = np.linalg.norm(states[-1, :2] - np.array(goal)) <= GOAL_TOL
    steps = len(states) - 1
    print(f"{name}: start {start} -> goal {goal}, {len(obstacles)} obstacle(s)")
    print(f"  reached goal       : {reached}")
    print(f"  number of steps    : {steps}")
    print(f"  time taken         : {steps * DT:.1f} s (simulated)")
    print(f"  avg solve time/step: {1000 * np.mean(solve_times):.1f} ms (incl. building the problem)")
    print(f"  final state        : x = {states[-1, 0]:.2f}, y = {states[-1, 1]:.2f}, "
          f"theta = {np.degrees(states[-1, 2]):.0f} deg")
    print(f"  direction changes  : {direction_changes(vs)}")
    if obstacles:
        d_min = min(point_polygon_distance(p, poly) for p in states[:, :2] for poly in obstacles)
        print(f"  closest distance   : {d_min:.4f} m  ({'OK' if d_min >= R else 'TOO CLOSE'}, R = {R} m)")
    else:
        print("  closest distance   : - (no obstacles)")

    plt.figure()
    for poly in obstacles:
        plt.fill(*poly.vertices.T, color="red", alpha=0.5)
    for i in range(0, len(plans), 10):
        plt.plot(plans[i][0], plans[i][1], "--", color="orange", alpha=0.8,
                 label="predicted horizon (every 10th step)" if i == 0 else None)
        plt.plot(plans[i][0, 0], plans[i][1, 0], ".", color="orange")
    plt.plot(states[:, 0], states[:, 1], "b-", label="driven path of P")
    plt.plot(*start[:2], "go", markersize=10, label="start A")
    plt.plot(*goal, "r*", markersize=15, label="goal B")
    plt.axis("equal"); plt.grid(True); plt.legend()
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(f"{name}")


def run_scenario(name, scenario, solve_delay=False, compensate=False):
    report_and_plot(name, scenario["start"], scenario["goal"], scenario["obstacles"], solve_delay, compensate)


if __name__ == "__main__":
    run_scenario("Test 1 (stage1)", STAGES["stage1"]())
    report_and_plot("Test 2 (empty room)", (0.0, 0.0, 0.0), (2.0, 3.0), [])
    run_scenario("Test 3 (stage1 with simulated solve delay), no compensation", STAGES["stage1"](),
                 solve_delay=True, compensate=False)
    run_scenario("Test 3 (stage1 with simulated solve delay), with compensation", STAGES["stage1"](),
                 solve_delay=True, compensate=True)
    run_scenario("stage2 (info only)", STAGES["stage2"]())
    run_scenario("stage3 seed 0 (info only)", STAGES["stage3"](0))
    run_scenario("stage3 seed 7 (info only)", STAGES["stage3"](7))
    plt.show()
