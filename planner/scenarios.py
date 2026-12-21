import numpy as np
from obstacles import Polygon, rectangle, point_polygon_distance, polygon_distance, wall_distance

# ---- shared numbers ----
R = 0.40
R_D = 1.5
GOAL_TOL = 0.2


# ---- random rooms ----

def random_obstacles(rng, n_obstacles, low, high, allowed):
    circles, obstacles = [], []
    for i in range(n_obstacles):
        for _ in range(1000):
            c = rng.uniform(low, high)
            rho = rng.uniform(0.3, 0.7)
            k = rng.integers(3, 7)
            a0 = rng.uniform(0, 2 * np.pi)
            jitter = rng.uniform(-0.3 * np.pi / k, 0.3 * np.pi / k, k)
            angles = np.sort(a0 + 2 * np.pi * np.arange(k) / k + jitter)
            gaps_ok = all(np.linalg.norm(c - c2) - rho - rho2 > 2 * R for c2, rho2 in circles)
            if gaps_ok and allowed(c, rho):
                break
        else:
            raise RuntimeError(f"could not place obstacle {i}, use fewer obstacles")
        circles.append((c, rho))
        obstacles.append(Polygon(c + rho * np.column_stack([np.cos(angles), np.sin(angles)])))
    return obstacles, circles


def corners(size):
    far = size - 1
    return [(1, 1, np.pi / 4), (far, 1, 3 * np.pi / 4), (far, far, -3 * np.pi / 4), (1, far, -np.pi / 4)]


def search_room(seed, starts, size=10, n_obstacles=6):
    rng = np.random.default_rng(seed)
    room = (0, size, 0, size)
    xmin, xmax, ymin, ymax = room

    def allowed(c, rho):
        walls_ok = min(c[0] - xmin, xmax - c[0], c[1] - ymin, ymax - c[1]) - rho >= 2 * R
        starts_ok = all(np.linalg.norm(c - np.array(start[:2])) - rho >= R for start in starts)
        return walls_ok and starts_ok

    obstacles, circles = random_obstacles(rng, n_obstacles, [xmin, ymin], [xmax, ymax], allowed)

    for _ in range(1000):
        t = rng.uniform([xmin + R, ymin + R], [xmax - R, ymax - R])
        obstacles_ok = all(np.linalg.norm(t - c) - rho >= R + 0.2 for c, rho in circles)
        starts_ok = all(np.linalg.norm(t - np.array(start[:2])) >= R_D + 1 for start in starts)
        if obstacles_ok and starts_ok:
            break
    else:
        raise RuntimeError("could not place the target, use fewer obstacles")
    target = (round(float(t[0]), 3), round(float(t[1]), 3))
    return obstacles, room, target


# ---- stages ----

def stage1():
    return {"name": "stage1",
            "obstacles": [rectangle(3, 0, 1, 1)],
            "starts": [(0, 0, 0)],
            "goals": [(6, 0)]}


def stage2():
    return {"name": "stage2",
            "obstacles": [rectangle(2.5, 0.5, 1.0, 1.0),
                          rectangle(5.5, -0.8, 0.8, 1.6),
                          rectangle(8.5, 0.6, 1.2, 0.8)],
            "starts": [(0, 0, 0)],
            "goals": [(11, 0)]}


def stage3(seed=0):
    rng = np.random.default_rng(seed)
    start, goal = (0, 0, 0), (10, 0)

    def allowed(c, rho):
        return all(np.linalg.norm(c - np.array(p)) - rho >= R for p in [start[:2], goal])

    obstacles, _ = random_obstacles(rng, 6, [1.5, -3], [8.5, 3], allowed)
    return {"name": f"stage3_seed{seed}", "obstacles": obstacles, "starts": [start], "goals": [goal]}


def stage4(seed=0):
    start = (1, 1, 0)
    obstacles, room, target = search_room(seed, [start])
    return {"name": f"stage4_seed{seed}", "obstacles": obstacles, "starts": [start], "room": room, "target": target}


def stage5():
    return {"name": "stage5",
            "obstacles": [],
            "starts": [(0, 0, 0), (4, -4, np.pi / 2)],
            "goals": [(8, 0), (4, 4)]}


def stage6(seed=0, n_cars=4):
    starts = corners(10)
    obstacles, room, target = search_room(seed, starts)
    name = f"stage6_seed{seed}" if n_cars == 4 else f"stage6_seed{seed}_{n_cars}cars"
    return {"name": name, "obstacles": obstacles, "starts": starts[:n_cars], "room": room, "target": target}


def large(seed=0, n_cars=4):
    starts = corners(20)
    obstacles, room, target = search_room(seed, starts, size=20, n_obstacles=30)
    name = f"large_seed{seed}" if n_cars == 4 else f"large_seed{seed}_{n_cars}cars"
    return {"name": name, "obstacles": obstacles, "starts": starts[:n_cars], "room": room, "target": target,
            "t_max": 300.0}


STAGES = {"stage1": stage1, "stage2": stage2, "stage3": stage3, "stage4": stage4, "stage5": stage5,
          "stage6": stage6, "large": large}
SEEDED = ("stage3", "stage4", "stage6", "large")


def make_scenario(name, seed=0, n_cars=4):
    if name in ("stage6", "large"):
        return STAGES[name](seed, n_cars)
    if name in SEEDED:
        return STAGES[name](seed)
    return STAGES[name]()


# ---- clearance checks ----

def check(scenario):
    print(scenario["name"])
    results = []

    def report(label, distance, need):
        results.append(distance >= need)
        print(f"  {label}: {distance:.2f} m  {'OK' if distance >= need else 'TOO CLOSE'} (>= {need:.1f} m)")

    obstacles = scenario["obstacles"]
    points = [("start", start[:2]) for start in scenario["starts"]] + [("goal", g) for g in scenario.get("goals", [])]
    if "target" in scenario:
        points.append(("target", scenario["target"]))
    for label, p in points:
        if obstacles:
            need = R + 0.2 if label == "target" else R
            report(f"{label} {tuple(p)} to nearest obstacle", min(point_polygon_distance(p, o) for o in obstacles), need)
    for i in range(len(obstacles)):
        for j in range(i + 1, len(obstacles)):
            report(f"gap obstacle {i}-{j}", polygon_distance(obstacles[i], obstacles[j]), 2 * R)
    if "room" in scenario:
        room = scenario["room"]
        for i, o in enumerate(obstacles):
            report(f"obstacle {i} to nearest wall", min(wall_distance(v, room) for v in o.vertices), 2 * R)
        for label, p in points:
            report(f"{label} {tuple(p)} to nearest wall", wall_distance(p, room), R)
        for start in scenario["starts"]:
            report(f"target to start {tuple(start[:2])}",
                   np.linalg.norm(np.array(scenario["target"]) - np.array(start[:2])), R_D + 1)
    return all(results)


if __name__ == "__main__":
    for name in STAGES:
        print("OK" if check(make_scenario(name)) else "NOT OK")
