"""Distributed random walk MPC for several robots: the parts that are not ROS and not the QP itself.

Every robot runs its own controller_node.py (its own MPC and its own random walk). The robots only share one
thing: their predicted trajectory (the MPC plan, as nav_msgs/Path on /<name>/plan). From those messages each
robot knows
  1. where the others will be in the next N steps  -> robot-robot collision constraints (soft, mpc.py)
  2. where the others have been (the first pose of every plan is the robot's position at that time)
                                                   -> traveled-path constraints (HARD, mpc.py)

TRAVELED-PATH CONSTRAINT (our reading of "hard constraints on the traveled path"):
  During the random walk (search) phase, a robot may not drive over the path that ANOTHER robot has already
  driven: its robot circle (+ margin) must stay out of a corridor of half-width TRAIL_WIDTH around that path.
  It is the hard version of "robots are strongly discouraged to enter each other's explored space": a
  penalty can be paid, a hard constraint cannot. Change it with:
    TRAIL_WIDTH  0.0 = the other robot's centre line (my circle may not touch the line it drove),
                 robot radius = its whole swept area, sensor radius = everything it has seen.
    TRAIL_SELF   True = a robot also may not drive over its OWN path (older than TRAIL_SELF_DELAY).
    TRAIL_DELAY  path younger than this is left out: that is where the other robot itself still is (the
                 robot-robot constraint handles it), and its newest plan may not have arrived yet. Keep it short:
                 a robot that follows another one closer than TRAIL_DELAY * speed would drive on its path
                 before that path counts (with 3 s this happened in tests; 0.5 s * 1 m/s < D = 0.68 m cannot).
    -p trail:=false on the node switches the constraint off (only the robot-robot avoidance is left).
  Once a robot has the target in sight (switch to the target, see random_walk.py) the search is over, and the
  traveled paths no longer apply to it (otherwise a path between it and the target could make it unreachable).

How a path is stored: a polyline, simplified on the fly (a point is only kept when the straight line would
be more than TRAIL_TOL off the driven path, or after TRAIL_SEG_MAX metres). Each piece is a capsule
(segment + radius TRAIL_WIDTH + TRAIL_TOL, so it covers the true path). The MPC gets the TRAIL_SLOTS pieces
closest to the robot (within reach of its horizon), the random walk all pieces within WP_REACH.

No ROS imports here: the same file is used offline and in ROS2.
"""
import numpy as np

TRAIL_WIDTH = 0.0           # half-width of the forbidden corridor around a traveled path [m] (see above)
TRAIL_TOL = 0.03            # simplification tolerance of a stored path [m] (added to the capsule radius)
TRAIL_STEP = 0.01           # positions closer than this to the last stored one are ignored [m]
TRAIL_SEG_MAX = 2.0         # longest stored piece [m]
TRAIL_DELAY = 0.5           # path of another robot counts once it is this old [s]
TRAIL_SELF = False          # also the robot's own path (see above)
TRAIL_SELF_DELAY = 10.0     # own path counts once it is this old [s] (only with TRAIL_SELF)
TRAIL_SLOTS = 12            # traveled-path pieces given to the MPC (closest first)
NB_RANGE = 6.0              # other robots farther away than this are ignored by the MPC [m]
WP_REACH = 6.0              # traveled-path pieces within this distance are given to the random walk [m]


class Trail:
    """The path one robot has driven, as a simplified polyline with a time for every corner."""

    def __init__(self, tol=TRAIL_TOL, seg_max=TRAIL_SEG_MAX, step=TRAIL_STEP):
        self.tol, self.seg_max, self.step = tol, seg_max, step
        self.corners = []            # [(x, y, t)] kept corners
        self.open = []               # [(x, y, t)] positions after the last corner (not simplified yet)

    def add(self, p, t):
        p = np.asarray(p, dtype=float)[:2]
        if not self.corners:
            self.corners.append((p[0], p[1], t))
            return
        last = self.open[-1] if self.open else self.corners[-1]
        if np.hypot(p[0] - last[0], p[1] - last[1]) < self.step:
            if self.open:                                            # standing still: the piece is still there now
                self.open[-1] = (last[0], last[1], t)
            return
        a = np.array(self.corners[-1][:2])
        pts = np.array([q[:2] for q in self.open]) if self.open else np.zeros((0, 2))
        if not self._fits(a, p, pts):
            self.corners.append(self.open[-1])                      # the line a -> p would cut a corner: close
            self.open = []
        self.open.append((p[0], p[1], t))

    def _fits(self, a, b, pts):
        """True if all pts are within tol of segment a-b, and a-b is not longer than seg_max."""
        if np.linalg.norm(b - a) > self.seg_max:
            return False
        return len(pts) == 0 or bool(np.all(seg_dist(pts, a[None], b[None])[:, 0] <= self.tol))

    def pieces(self, t_max=np.inf):
        """Segments (S x 2 x 2) and their end times (S): the path driven up to time t_max.
        The last, still open piece goes from the last corner to the newest position. A piece that was
        driven partly before t_max is cut at t_max (the open positions have their own times, so it is cut
        between the last two stored positions before and after t_max)."""
        pts = self.corners + self.open
        if len(pts) < 2:
            return np.zeros((0, 2, 2)), np.zeros(0)
        P = np.array(pts)
        n_c = len(self.corners)
        # simplified pieces: corner -> corner, and the last corner -> newest position
        ends = list(range(1, n_c)) + ([len(P) - 1] if self.open else [])
        starts = list(range(0, n_c - 1)) + ([n_c - 1] if self.open else [])
        seg, t_end = [], []
        for i0, i1 in zip(starts, ends):
            if P[i1, 2] <= t_max:
                seg.append([P[i0, :2], P[i1, :2]]); t_end.append(P[i1, 2])
            elif P[i0, 2] < t_max:                                       # driven partly before t_max: cut
                if i1 > n_c - 1:                                         # open piece: positions with times
                    k = n_c - 1 + int(np.searchsorted(P[n_c:, 2], t_max, side='right'))  # last one <= t_max
                    if k > i0:
                        seg.append([P[i0, :2], P[k, :2]]); t_end.append(P[k, 2])
                else:                                                    # closed piece: by time, linearly
                    f = (t_max - P[i0, 2]) / (P[i1, 2] - P[i0, 2])
                    seg.append([P[i0, :2], P[i0, :2] + f * (P[i1, :2] - P[i0, :2])]); t_end.append(t_max)
        if not seg:
            return np.zeros((0, 2, 2)), np.zeros(0)
        return np.array(seg), np.array(t_end)

    def points(self):
        """All corners and the newest position (M x 2), for plots."""
        pts = self.corners + (self.open[-1:] if self.open else [])
        return np.array([q[:2] for q in pts]).reshape(-1, 2)


def seg_dist(pts, a, b):
    """Distance from every point (M x 2) to every segment a[s]-b[s] (S x 2). Returns M x S."""
    pts = np.atleast_2d(pts)[:, None, :]
    ab = b - a                                                       # S x 2
    L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-18)
    t = np.clip(np.sum((pts - a) * ab, axis=2) / L2, 0.0, 1.0)       # M x S
    return np.linalg.norm(pts - (a + t[..., None] * ab), axis=2)


def trail_segments(trails, now, self_name=None, delay=TRAIL_DELAY, use_self=TRAIL_SELF, self_delay=TRAIL_SELF_DELAY):
    """All traveled-path pieces that count for robot self_name at time now (S x 2 x 2).
    trails: {name: Trail}. Other robots' pieces older than delay; own pieces only with use_self."""
    segs = []
    for name, tr in trails.items():
        if name == self_name and not use_self:
            continue
        s, _ = tr.pieces(now - (self_delay if name == self_name else delay))
        segs.append(s)
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def nearest_capsules(segs, p, radius, reach, slots):
    """The (at most slots) pieces closest to p within reach, as capsule dicts for mpc.solve_mpc."""
    if len(segs) == 0:
        return []
    d = seg_dist(np.asarray(p, dtype=float)[:2], segs[:, 0], segs[:, 1])[0] - radius
    idx = [i for i in np.argsort(d)[:slots] if d[i] <= reach]
    return [{'type': 'capsule', 'a': segs[i, 0].copy(), 'b': segs[i, 1].copy(), 'radius': radius} for i in idx]


def nearby_segments(segs, p, reach):
    """Pieces within reach of p (for the random walk's waypoint checks)."""
    if len(segs) == 0:
        return segs
    d = seg_dist(np.asarray(p, dtype=float)[:2], segs[:, 0], segs[:, 1])[0]
    return segs[d <= reach]


def align_plan(P, stamp, now, n_steps, dt):
    """Another robot's plan P (2 x M positions at stamp, stamp + dt, ...) at THIS robot's steps
    now, now + dt, ..., now + n_steps * dt (2 x n_steps+1). Before the plan: its first position,
    after the end: its last position (the robot is assumed to stop there)."""
    P = np.asarray(P, dtype=float)
    m = int(round((now - stamp) / dt))
    idx = np.clip(np.arange(n_steps + 1) + m, 0, P.shape[1] - 1)
    return P[:, idx]
