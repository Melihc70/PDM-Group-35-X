"""Scenarios: one description per stage, used by both Gazebo (worlds/make_world.py) and the MPC.

Each stage is a function returning
    {"name": str, "obstacles": [Polygon, ...], "start": (x, y, theta), "goal": (x, y)}

Run `python scenarios.py` to check the clearances of every stage.
"""
import numpy as np
from obstacles import rectangle, polygons_intersect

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


STAGES = {"stage1": stage1, "stage2": stage2}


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
        check(make())
