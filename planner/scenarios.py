"""Scenarios: one description per stage, used by both Gazebo (worlds/make_world.py) and the MPC.

Each stage is a function returning
    {"name": str, "obstacles": [Polygon, ...], "start": (x, y, theta), "goal": (x, y)}

Run `python scenarios.py` to check the clearances of every stage.
"""
import numpy as np
from obstacles import Polygon, rectangle, polygons_intersect

R = 0.40   # radius of the disc around the car [m]


def stage1():
    return {"name": "stage1",
            "obstacles": [rectangle(3, 0, 1, 1)],
            "start": (0, 0, 0),
            "goal": (6, 0)}


def stage2():
    # three rectangles, alternating below / above y = 0, so the car has to weave
    return {"name": "stage2",
            "obstacles": [rectangle(2.5, 0.5, 1.0, 1.0),
                          rectangle(4.5, -0.8, 0.8, 1.6),
                          rectangle(6.5, 0.6, 1.2, 0.8)],
            "start": (0, 0, 0),
            "goal": (8, 0)}


def stage3(seed=0, n_obstacles=6, r=R):
    """Random convex obstacles. The same seed always gives the same room.

    Each obstacle is k points spread around a circle (centre c, radius rho) in sorted angle order,
    which is always a convex, counter-clockwise polygon lying inside that circle.
    The checks below use only the circles.
    """
    rng = np.random.default_rng(seed)
    start, goal = (0, 0, 0), (10, 0)
    circles, obstacles = [], []          # circles: (centre, rho) of the obstacles placed so far
    for i in range(n_obstacles):
        for _ in range(1000):
            c = rng.uniform([1.5, -3], [8.5, 3])
            rho = rng.uniform(0.3, 0.7)
            k = rng.integers(3, 7)       # 3, 4, 5 or 6 corners
            # corners spread evenly around the circle (no slivers), each moved by a small random jitter
            a0 = rng.uniform(0, 2 * np.pi)
            jitter = rng.uniform(-0.3 * np.pi / k, 0.3 * np.pi / k, k)
            angles = np.sort(a0 + 2 * np.pi * np.arange(k) / k + jitter)
            # gap between two circles = centre distance - both radii; must be > 2r
            gaps_ok = all(np.linalg.norm(c - c2) - rho - rho2 > 2 * r for c2, rho2 in circles)
            # distance from start / goal to the circle = centre distance - rho; must be >= r
            ends_ok = all(np.linalg.norm(c - np.array(p)) - rho >= r for p in [start[:2], goal])
            if gaps_ok and ends_ok:
                break
        else:
            raise RuntimeError(f"could not place obstacle {i}, use fewer obstacles")
        circles.append((c, rho))
        obstacles.append(Polygon(c + rho * np.column_stack([np.cos(angles), np.sin(angles)])))
    return {"name": f"stage3_seed{seed}", "obstacles": obstacles, "start": start, "goal": goal}


STAGES = {"stage1": stage1, "stage2": stage2, "stage3": stage3}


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
    return ok


if __name__ == "__main__":
    for make in STAGES.values():
        check(make())          # stage3 with its default seed 0
