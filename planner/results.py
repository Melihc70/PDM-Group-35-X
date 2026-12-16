import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from obstacles import point_polygon_distance, wall_distance
from scenarios import R_D

matplotlib.use("Agg")

CAR_COLORS = ["tab:blue", "tab:orange", "tab:purple", "tab:cyan"]


# ---- metrics ----

def direction_changes(vs):
    vs = np.array(vs)
    signs = np.sign(vs[np.abs(vs) > 5e-4])
    return int(np.sum(signs[1:] != signs[:-1]))


def metrics(scenario, paths, vs):
    points = np.vstack([path[:, :2] for path in paths])
    closest_obstacle = min((point_polygon_distance(p, o) for p in points for o in scenario["obstacles"]),
                           default=np.inf)
    closest_wall = min(wall_distance(p, scenario["room"]) for p in points) if "room" in scenario else np.inf
    closest_car = np.inf
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            closest_car = min(closest_car, np.linalg.norm(paths[i][:, :2] - paths[j][:, :2], axis=1).min())
    return {"closest_obstacle": closest_obstacle, "closest_wall": closest_wall, "closest_car": closest_car,
            "lengths": [np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)) for path in paths],
            "direction_changes": [direction_changes(v) for v in vs]}


# ---- plot ----

def plot_run(scenario, paths, filename, title, explored_map=None):
    plt.figure(figsize=(7, 7))
    if explored_map is not None:
        xmin, xmax, ymin, ymax = scenario["room"]
        plt.imshow(explored_map.T, origin="lower", extent=(xmin, xmax, ymin, ymax),
                   cmap="Greens", alpha=0.3, vmin=0, vmax=1)
    for obstacle in scenario["obstacles"]:
        plt.fill(*obstacle.vertices.T, color="red", alpha=0.5)
    if "room" in scenario:
        xmin, xmax, ymin, ymax = scenario["room"]
        plt.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k-")
    for i, path in enumerate(paths):
        plt.plot(path[:, 0], path[:, 1], "-", color=CAR_COLORS[i], label=f"car {i}")
        plt.plot(*scenario["starts"][i][:2], "o", color=CAR_COLORS[i], markersize=10)
    for i, goal in enumerate(scenario.get("goals", [])):
        plt.plot(*goal, "*", color=CAR_COLORS[i], markersize=15)
    if "target" in scenario:
        tx, ty = scenario["target"]
        angles = np.linspace(0, 2 * np.pi, 100)
        plt.plot(tx, ty, "r*", markersize=15, label="target")
        plt.plot(tx + R_D * np.cos(angles), ty + R_D * np.sin(angles), "r--", label="R_D around the target")
    plt.axis("equal"); plt.grid(True); plt.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.xlabel("x [m]"); plt.ylabel("y [m]")
    plt.title(title)
    path = os.path.expanduser(filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
