"""Scenarios: one description per stage, used by both Gazebo (worlds/make_world.py) and the MPC.

Each stage is a function returning
    {"name": str, "obstacles": [Polygon, ...], "start": (x, y, theta), "goal": (x, y)}

Run `python scenarios.py` to check the clearances of every stage.
"""
import numpy as np
from obstacles import Polygon, rectangle, polygons_intersect

R = 0.40   # radius of the disc around the car [m]
R_D = 1.5  # stage 4: detection radius, the target is found when it is this close to the car [m]
GOAL_TOL = 0.2  # stages 1-3: the goal is reached when ||p - goal|| <= GOAL_TOL [m]


def stage1():
    return {"name": "stage1",
            "obstacles": [rectangle(3, 0, 1, 1)],
            "start": (0, 0, 0),
            "goal": (6, 0)}


def stage2():
    # three rectangles, alternating above / below y = 0, so the car has to weave.
    # They are spread out (3 m apart in x) so a car with r = 0.40 m and R_min = 0.52 m can weave
    # between the inflated blocks without full-lock turns or reversing.
    return {"name": "stage2",
            "obstacles": [rectangle(2.5, 0.5, 1.0, 1.0),
                          rectangle(5.5, -0.8, 0.8, 1.6),
                          rectangle(8.5, 0.6, 1.2, 0.8)],
            "start": (0, 0, 0),
            "goal": (11, 0)}


def random_obstacles(rng, n_obstacles, low, high, allowed, r=R):
    """Draw n_obstacles random convex polygons with centres uniform in the box [low, high].

    Each obstacle is k points spread around a circle (centre c, radius rho) in sorted angle order,
    which is always a convex, counter-clockwise polygon lying inside that circle.
    The checks use only the circles: an obstacle is redrawn if its circle is closer than 2r to an
    earlier one, or if allowed(c, rho) (the stage's own rules) is False.
    Returns the polygons and their circles [(c, rho), ...].
    """
    circles, obstacles = [], []          # circles: (centre, rho) of the obstacles placed so far
    for i in range(n_obstacles):
        for _ in range(1000):
            c = rng.uniform(low, high)
            rho = rng.uniform(0.3, 0.7)
            k = rng.integers(3, 7)       # 3, 4, 5 or 6 corners
            # corners spread evenly around the circle (no slivers), each moved by a small random jitter
            a0 = rng.uniform(0, 2 * np.pi)
            jitter = rng.uniform(-0.3 * np.pi / k, 0.3 * np.pi / k, k)
            angles = np.sort(a0 + 2 * np.pi * np.arange(k) / k + jitter)
            # gap between two circles = centre distance - both radii; must be > 2r
            gaps_ok = all(np.linalg.norm(c - c2) - rho - rho2 > 2 * r for c2, rho2 in circles)
            if gaps_ok and allowed(c, rho):
                break
        else:
            raise RuntimeError(f"could not place obstacle {i}, use fewer obstacles")
        circles.append((c, rho))
        obstacles.append(Polygon(c + rho * np.column_stack([np.cos(angles), np.sin(angles)])))
    return obstacles, circles


def stage3(seed=0, n_obstacles=6, r=R):
    """Random convex obstacles between start and goal. The same seed always gives the same room."""
    rng = np.random.default_rng(seed)
    start, goal = (0, 0, 0), (10, 0)

    def allowed(c, rho):
        # distance from start / goal to the circle = centre distance - rho; must be >= r
        return all(np.linalg.norm(c - np.array(p)) - rho >= r for p in [start[:2], goal])

    obstacles, _ = random_obstacles(rng, n_obstacles, [1.5, -3], [8.5, 3], allowed, r)
    return {"name": f"stage3_seed{seed}", "obstacles": obstacles, "start": start, "goal": goal}


def stage4(seed=0, n_obstacles=6, r=R):
    """Closed 10 x 10 m room with random obstacles and a hidden target.

    The car does not know the target; it is found when the target is within R_D of the car.
    "goal" = "target", so code that draws or checks the goal keeps working.
    """
    rng = np.random.default_rng(seed)
    room = (0, 10, 0, 10)                      # (xmin, xmax, ymin, ymax)
    xmin, xmax, ymin, ymax = room
    start = (1, 1, 0)

    def allowed(c, rho):
        # circle at least 2r from every wall (the car can pass along a wall) and >= r from the start
        walls_ok = min(c[0] - xmin, xmax - c[0], c[1] - ymin, ymax - c[1]) - rho >= 2 * r
        start_ok = np.linalg.norm(c - np.array(start[:2])) - rho >= r
        return walls_ok and start_ok

    obstacles, circles = random_obstacles(rng, n_obstacles, [xmin, ymin], [xmax, ymax], allowed, r)

    # target: >= r from every wall (drawn in that box), >= r + 0.2 from every obstacle circle,
    # and >= R_D + 1 from the start, so it is not seen at the start
    for _ in range(1000):
        t = rng.uniform([xmin + r, ymin + r], [xmax - r, ymax - r])
        obstacles_ok = all(np.linalg.norm(t - c) - rho >= r + 0.2 for c, rho in circles)
        start_ok = np.linalg.norm(t - np.array(start[:2])) >= R_D + 1
        if obstacles_ok and start_ok:
            break
    else:
        raise RuntimeError("could not place the target, use fewer obstacles")
    target = (round(float(t[0]), 3), round(float(t[1]), 3))
    return {"name": f"stage4_seed{seed}", "obstacles": obstacles, "start": start, "goal": target,
            "room": room, "target": target, "detect_radius": R_D}


STAGES = {"stage1": stage1, "stage2": stage2, "stage3": stage3, "stage4": stage4}


# ---- clearance checks -------------------------------------------------------

def point_segment_distance(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(p - (a + t * (b - a)))


def point_polygon_distance(p, poly):
    """0 if p is inside, otherwise the distance to the closest edge."""
    p = np.asarray(p, dtype=float)
    if poly.contains(p):
        return 0.0
    V = poly.vertices
    return min(point_segment_distance(p, V[i], V[(i + 1) % len(V)]) for i in range(len(V)))


def polygon_distance(A, B):
    """0 if A and B overlap, otherwise the smallest corner-to-edge distance (exact for convex polygons)."""
    if polygons_intersect(A, B):
        return 0.0
    return min(min(point_polygon_distance(v, B) for v in A.vertices),
               min(point_polygon_distance(v, A) for v in B.vertices))


def check(scenario, r=R):
    """Print the clearances; return True if start/goal are >= r from every obstacle
    and every gap between two obstacles is wider than 2r."""
    ok = True
    print(f"{scenario['name']}  (r = {r} m, gaps must be > {2 * r} m)")
    obs = scenario["obstacles"]
    for label, p in [("start", scenario["start"][:2]), ("goal", scenario["goal"])]:
        d = min(point_polygon_distance(p, o) for o in obs)
        ok &= d >= r
        print(f"  {label:5s} {tuple(p)}: closest obstacle at {d:.2f} m  {'OK' if d >= r else 'TOO CLOSE'}")
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            d = polygon_distance(obs[i], obs[j])
            ok &= d > 2 * r
            print(f"  gap obstacle {i}-{j}: {d:.2f} m  {'OK' if d > 2 * r else 'TOO NARROW'}")
    if "room" in scenario:
        xmin, xmax, ymin, ymax = scenario["room"]

        def wall_distance(points):
            P = np.atleast_2d(points)
            return min((P[:, 0] - xmin).min(), (xmax - P[:, 0]).min(), (P[:, 1] - ymin).min(), (ymax - P[:, 1]).min())

        for i, o in enumerate(obs):
            d = wall_distance(o.vertices)
            ok &= d >= 2 * r
            print(f"  obstacle {i} to nearest wall: {d:.2f} m  {'OK' if d >= 2 * r else 'TOO CLOSE'} (>= {2 * r} m)")
        t, start = np.array(scenario["target"]), np.array(scenario["start"][:2])
        checks = [("start to nearest wall", wall_distance(start), r),
                  ("target to nearest wall", wall_distance(t), r),
                  ("target to nearest obstacle", min(point_polygon_distance(t, o) for o in obs), r + 0.2),
                  ("target to start", np.linalg.norm(t - start), scenario["detect_radius"] + 1)]
        for label, d, need in checks:
            ok &= d >= need
            print(f"  {label}: {d:.2f} m  {'OK' if d >= need else 'TOO CLOSE'} (>= {need:.1f} m)")
    return ok


if __name__ == "__main__":
    for make in STAGES.values():
        check(make())          # stage3 and stage4 with their default seed 0
