import numpy as np


# ---- convex polygons ----

class Polygon:
    def __init__(self, vertices):
        V = np.asarray(vertices, dtype=float)
        area = 0.5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])
        if area < 0:
            V = V[::-1]
        self.vertices = V
        edges = np.roll(V, -1, axis=0) - V
        n = np.column_stack([edges[:, 1], -edges[:, 0]])
        self.normals = n / np.linalg.norm(n, axis=1, keepdims=True)
        self.offsets = np.sum(self.normals * V, axis=1)

    def contains(self, p):
        return bool(np.all(self.normals @ p < self.offsets))


def rectangle(cx, cy, w, h):
    return Polygon([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                    [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])


def polygons_intersect(A, B):
    for n in np.vstack([A.normals, B.normals]):
        pa, pb = A.vertices @ n, B.vertices @ n
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


# ---- distances ----

def point_segment_distance(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(p - (a + t * (b - a)))


def point_polygon_distance(p, poly):
    p = np.asarray(p, dtype=float)
    if poly.contains(p):
        return 0.0
    V = poly.vertices
    return min(point_segment_distance(p, V[i], V[(i + 1) % len(V)]) for i in range(len(V)))


def polygon_distance(A, B):
    if polygons_intersect(A, B):
        return 0.0
    return min(min(point_polygon_distance(v, B) for v in A.vertices),
               min(point_polygon_distance(v, A) for v in B.vertices))


def wall_distance(p, room):
    xmin, xmax, ymin, ymax = room
    return min(p[0] - xmin, xmax - p[0], p[1] - ymin, ymax - p[1])
