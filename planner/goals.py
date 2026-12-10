"""Random 2D goal positions that the car can reach (in theory).
 
Inputs : world bounds, obstacles (circles, rectangles, polygons), robot size (rectangle), number of goals.
Output : n goals [x, y], as a numpy array (offline) or published on a ROS2 topic (optional, --ros).
 
Two ways to run:
  offline : obstacles, bounds, robot size and start from a json file (--config)
  --ros   : obstacles from the topic /obstacles (visualization_msgs/MarkerArray: CYLINDER = circle,
            CUBE = rectangle, LINE_STRIP = polygon) and the start from /car/odom.
            Bounds and robot size still come from the json / command line. If a topic stays
            silent for --wait seconds, the json values are used instead.
 
"Reachable in theory" (default) means, for every goal:
  1. inside the world, at least one robot radius away from the walls,
  2. not in collision: the robot, as a circle around its rectangle, does not touch any obstacle,
  3. connected to the start position through free space (flood fill / BFS on an occupancy grid).
Why a circle: then the heading does not matter, so a path for the circle is a path for the car
in any heading. A car that can also reverse can follow any path in open free space (with
back-and-forth manoeuvres), so this is enough "in theory". It is conservative: narrow gaps that
the rectangle fits through sideways are treated as closed.
 
No ROS imports at the top: the same file is used offline and in ROS2 (like mpc.py).
 
Usage:
    python3 goals.py --config world.json -n 10 --seed 1 --plot goals.png
    python3 goals.py --config world.json -n 10 --ros          # obstacles from /obstacles, goals on /goals
    python3 obstacle_publisher.py --config world.json         # (test) publish the json obstacles on /obstacles
"""
import argparse
import json
from collections import deque
 
import numpy as np
 
 
# ---------------------------------------------------------------- obstacles
 
def rect_to_polygon(center, size, yaw=0.0):
    """Rectangle (center [x, y], size [length, width], yaw [rad]) -> 4 corners (4 x 2)."""
    l, w = size[0] / 2, size[1] / 2
    corners = np.array([[l, w], [-l, w], [-l, -w], [l, -w]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return corners @ R.T + np.asarray(center, dtype=float)
 
 
def dist_to_polygon(pts, poly):
    """Distance from each point (M x 2) to a polygon (K x 2). 0 inside the polygon."""
    poly = np.asarray(poly, dtype=float)
    d = np.full(len(pts), np.inf)
    inside = np.zeros(len(pts), dtype=bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):              # every edge a -> b
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)         # closest point on the edge
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
        # ray casting: does a ray to +x cross this edge?
        crosses = (a[1] > pts[:, 1]) != (b[1] > pts[:, 1])
        x_cross = a[0] + (pts[:, 1] - a[1]) * ab[0] / np.where(ab[1] == 0, 1e-12, ab[1])
        inside ^= crosses & (pts[:, 0] < x_cross)
    d[inside] = 0.0
    return d
 
 
def clearance(pts, obstacles, bounds):
    """Distance from each point (M x 2) to the nearest obstacle or world wall."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    x_min, x_max, y_min, y_max = bounds
    d = np.min([pts[:, 0] - x_min, x_max - pts[:, 0],              # walls of the world
                pts[:, 1] - y_min, y_max - pts[:, 1]], axis=0)
    for ob in obstacles:
        if ob['type'] == 'circle':
            d_ob = np.linalg.norm(pts - np.asarray(ob['center']), axis=1) - ob['radius']
        elif ob['type'] == 'rect':
            d_ob = dist_to_polygon(pts, rect_to_polygon(ob['center'], ob['size'], ob.get('yaw', 0.0)))
        elif ob['type'] == 'polygon':
            d_ob = dist_to_polygon(pts, ob['points'])
        else:
            raise ValueError(f"unknown obstacle type: {ob['type']}")
        d = np.minimum(d, np.maximum(d_ob, 0.0))                     # 0 inside an obstacle
    return d
 
 
def robot_radius(length, width, mode='circumscribed'):
    """Radius of the circle used for the robot.
    circumscribed: circle around the rectangle (safe for any heading, default)
    inscribed    : circle inside the rectangle (optimistic, NOT collision free in every heading)"""
    if mode == 'circumscribed':
        return 0.5 * np.hypot(length, width)
    if mode == 'inscribed':
        return 0.5 * min(length, width)
    raise ValueError(f'unknown radius mode: {mode}')
 
 
# ---------------------------------------------------------------- goals
 
def generate_goals(n, bounds, obstacles, robot_size, start=(0.0, 0.0),
                   reachable=True, min_sep=0.0, min_start_dist=0.0, margin=0.0,
                   radius_mode='circumscribed', resolution=0.1, seed=None, max_tries=10000):
    """Generate n random goals [x, y] (n x 2 array).
 
    n           : number of goals
    bounds      : world [x_min, x_max, y_min, y_max] [m]
    obstacles   : list of dicts, e.g. {'type': 'circle', 'center': [x, y], 'radius': r}
                                       {'type': 'rect', 'center': [x, y], 'size': [l, w], 'yaw': 0.0}
                                       {'type': 'polygon', 'points': [[x, y], ...]}
    robot_size  : [length, width] of the robot rectangle [m]
    start       : robot start position [x, y] (only used for the reachability check and min_start_dist)
    reachable   : True  -> goals connected to start through free space (default)
                  False -> goals only collision free (may be in a closed-off area)
    min_sep     : minimum distance between two goals [m]
    min_start_dist : minimum distance from a goal to the start [m]
    margin      : extra safety distance on top of the robot radius [m]
    radius_mode : 'circumscribed' (safe, default) or 'inscribed' (optimistic)
    resolution  : grid cell size [m] for the flood fill
    seed        : random seed (same seed -> same goals)
    """
    rng = np.random.default_rng(seed)
    r = robot_radius(*robot_size, mode=radius_mode) + margin       # needed clearance for the robot
    x_min, x_max, y_min, y_max = bounds
 
    # Occupancy grid: one point per cell center
    xs = np.arange(x_min + resolution / 2, x_max, resolution)
    ys = np.arange(y_min + resolution / 2, y_max, resolution)
    X, Y = np.meshgrid(xs, ys, indexing='ij')                      # cell (i, j) -> (xs[i], ys[j])
    centers = np.column_stack([X.ravel(), Y.ravel()])
    # A cell is free if EVERY point in it has clearance >= r. Clearance changes at most 1 m per m,
    # and a point in the cell is at most resolution/sqrt(2) from the center, so add that.
    free = (clearance(centers, obstacles, bounds) >= r + resolution / np.sqrt(2)).reshape(X.shape)
 
    if reachable:
        # Flood fill (BFS) from the start cell, 4-connected so we never cut a corner of an obstacle
        i0 = int((start[0] - x_min) // resolution)
        j0 = int((start[1] - y_min) // resolution)
        if not (0 <= i0 < free.shape[0] and 0 <= j0 < free.shape[1]) or not free[i0, j0]:
            raise ValueError('start is outside the world or too close to an obstacle/wall '
                             '(try a smaller resolution or move the start)')
        ok = np.zeros_like(free)
        ok[i0, j0] = True
        queue = deque([(i0, j0)])
        while queue:
            i, j = queue.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and not ok[a, b]:
                    ok[a, b] = True
                    queue.append((a, b))
    else:
        ok = free                                                   # any collision-free cell
 
    cells = np.argwhere(ok)                                         # candidate cells
    if len(cells) == 0:
        raise ValueError('no free space for goals (robot too big or world too full)')
 
    # Random cell (uniform over the free area), then a random point inside that cell.
    # Reject points too close to the start or to earlier goals.
    goals = []
    start = np.asarray(start, dtype=float)
    for _ in range(max_tries):
        i, j = cells[rng.integers(len(cells))]
        p = np.array([xs[i], ys[j]]) + rng.uniform(-resolution / 2, resolution / 2, size=2)
        if np.linalg.norm(p - start) < min_start_dist:
            continue
        if any(np.linalg.norm(p - g) < min_sep for g in goals):
            continue
        goals.append(p)
        if len(goals) == n:
            return np.array(goals)
    raise RuntimeError(f'only placed {len(goals)} of {n} goals in {max_tries} tries '
                       '(lower min_sep / min_start_dist or n)')
 
 
# ---------------------------------------------------------------- plot (optional, needs matplotlib)
 
def plot_goals(goals, bounds, obstacles, robot_size, start, radius_mode='circumscribed', margin=0.0, path=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
 
    r = robot_radius(*robot_size, mode=radius_mode) + margin
    fig, ax = plt.subplots(figsize=(7, 7))
    x_min, x_max, y_min, y_max = bounds
    ax.add_patch(Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False, lw=2, color='k'))
    for ob in obstacles:
        if ob['type'] == 'circle':
            ax.add_patch(Circle(ob['center'], ob['radius'], color='0.35'))
            ax.add_patch(Circle(ob['center'], ob['radius'] + r, fill=False, ls='--', color='0.6'))
        else:
            pts = ob['points'] if ob['type'] == 'polygon' else rect_to_polygon(ob['center'], ob['size'], ob.get('yaw', 0.0))
            ax.add_patch(Polygon(pts, color='0.35'))
    ax.add_patch(Rectangle((x_min + r, y_min + r), x_max - x_min - 2 * r, y_max - y_min - 2 * r,
                           fill=False, ls='--', color='0.6'))
    ax.plot(*start, 's', color='tab:blue', ms=10, label='start')
    ax.add_patch(Circle(start, r, fill=False, color='tab:blue'))
    ax.plot(goals[:, 0], goals[:, 1], 'o', color='tab:orange', label='goals')
    for k, g in enumerate(goals):
        ax.annotate(str(k), g, textcoords='offset points', xytext=(5, 5))
    ax.set_aspect('equal')
    ax.set_xlim(x_min - 0.5, x_max + 0.5)
    ax.set_ylim(y_min - 0.5, y_max + 0.5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.legend(loc='upper right')
    ax.set_title('dashed: obstacles grown by the robot radius')
    if path:
        fig.savefig(path, dpi=120, bbox_inches='tight')
    else:
        plt.show()
 
 
# ---------------------------------------------------------------- ROS2 (optional)
 
def yaw_from_quaternion(q):
    """Quaternion -> heading angle [rad] (same formula as controller_node.py)."""
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
 
 
def markers_to_obstacles(markers):
    """visualization_msgs/MarkerArray -> list of obstacle dicts (same format as the json).
 
    CYLINDER / SPHERE -> circle, radius = half of the largest of scale.x, scale.y (safe side)
    CUBE              -> rect, size = (scale.x, scale.y), yaw from the pose
    LINE_STRIP        -> polygon, corners in marker.points (in the marker's own frame, moved by its pose)
    Other types and DELETE markers are skipped. Only x and y are used (the world is 2D).
    """
    CUBE, SPHERE, CYLINDER, LINE_STRIP = 1, 2, 3, 4                  # Marker type numbers
    obstacles = []
    for m in markers.markers:
        if m.action != 0:                                            # 0 = ADD/MODIFY, others = delete
            continue
        p = m.pose.position
        yaw = float(yaw_from_quaternion(m.pose.orientation))
        if m.type in (CYLINDER, SPHERE):
            obstacles.append({'type': 'circle', 'center': [p.x, p.y], 'radius': max(m.scale.x, m.scale.y) / 2})
        elif m.type == CUBE:
            obstacles.append({'type': 'rect', 'center': [p.x, p.y], 'size': [m.scale.x, m.scale.y], 'yaw': yaw})
        elif m.type == LINE_STRIP and len(m.points) >= 3:
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            pts = np.array([[q.x, q.y] for q in m.points]) @ R.T + [p.x, p.y]
            if np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]                                       # closed strip repeats the first point
            obstacles.append({'type': 'polygon', 'points': pts.tolist()})
    return obstacles
 
 
def obstacles_to_markers(obstacles, frame_id='odom', stamp=None):
    """List of obstacle dicts -> visualization_msgs/MarkerArray (used by obstacle_publisher.py).
    Height 1 m, grey, so it also shows up nicely in RViz."""
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point
 
    msg = MarkerArray()
    for k, ob in enumerate(obstacles):
        m = Marker()
        m.header.frame_id = frame_id
        if stamp is not None:
            m.header.stamp = stamp
        m.ns, m.id, m.action = 'obstacles', k, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.z = 1.0
        m.color.r = m.color.g = m.color.b = 0.4
        m.color.a = 1.0
        if ob['type'] == 'circle':
            m.type = Marker.CYLINDER
            m.pose.position.x, m.pose.position.y = map(float, ob['center'])
            m.scale.x = m.scale.y = 2.0 * ob['radius']
        elif ob['type'] == 'rect':
            yaw = ob.get('yaw', 0.0)
            m.type = Marker.CUBE
            m.pose.position.x, m.pose.position.y = map(float, ob['center'])
            m.pose.orientation.z, m.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
            m.scale.x, m.scale.y = map(float, ob['size'])
        elif ob['type'] == 'polygon':
            m.type = Marker.LINE_STRIP
            m.scale.x = 0.05                                          # line width
            pts = list(ob['points']) + [ob['points'][0]]              # close the outline
            m.points = [Point(x=float(x), y=float(y)) for x, y in pts]
        msg.markers.append(m)
    return msg
 
 
def run_ros(n, cfg, gen_kwargs, obstacle_topic='/obstacles', odom_topic='/car/odom',
            goal_topic='/goals', frame_id='odom', wait=5.0):
    """ROS2 node: get the obstacles (and the start) from topics, then generate and publish the goals.
 
    LISTEN: obstacle_topic (visualization_msgs/MarkerArray)  -> obstacles
            odom_topic     (nav_msgs/Odometry)               -> start = current car position
    TALK  : goal_topic     (geometry_msgs/PoseArray, latched) -> the goals
    If nothing arrives within `wait` seconds, the obstacles / start from the json (cfg) are used.
    """
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from geometry_msgs.msg import Pose, PoseArray
    from nav_msgs.msg import Odometry
    from visualization_msgs.msg import MarkerArray
 
    class GoalNode(Node):
        def __init__(self):
            super().__init__('goal_generator')
            self.obstacles = None                                     # unknown until the first message
            self.start = None
            self.done = False
            self.create_subscription(MarkerArray, obstacle_topic, self.on_obstacles, 10)
            self.create_subscription(Odometry, odom_topic, self.on_odom, 10)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)   # latched: late nodes still get it
            self.goal_pub = self.create_publisher(PoseArray, goal_topic, qos)
            self.t0 = self.get_clock().now()
            self.create_timer(0.2, self.on_timer)
 
        def on_obstacles(self, msg):
            self.obstacles = markers_to_obstacles(msg)
 
        def on_odom(self, msg):
            p = msg.pose.pose.position
            self.start = [p.x, p.y]
 
        def on_timer(self):
            """Generate once, as soon as we have obstacles and start (or the wait time is over)."""
            if self.done:
                return
            waited = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
            if (self.obstacles is None or self.start is None) and waited < wait:
                return                                                # keep waiting
            obstacles, start = self.obstacles, self.start
            if obstacles is None:
                self.get_logger().warn(f'no obstacles on {obstacle_topic} after {wait} s, using the json obstacles')
                obstacles = cfg['obstacles']
            if start is None:
                self.get_logger().warn(f'no odometry on {odom_topic} after {wait} s, using the json start')
                start = cfg['start']
            self.done = True
 
            goals = generate_goals(n, cfg['bounds'], obstacles, cfg['robot_size'], start, **gen_kwargs)
            msg = PoseArray()
            msg.header.frame_id = frame_id
            msg.header.stamp = self.get_clock().now().to_msg()
            for x, y in goals:
                pose = Pose()
                pose.position.x, pose.position.y = float(x), float(y)
                pose.orientation.w = 1.0                              # no heading: goals are positions only
                msg.poses.append(pose)
            self.goal_pub.publish(msg)
            self.get_logger().info(f'{len(obstacles)} obstacles, start ({start[0]:.2f}, {start[1]:.2f}): '
                                   f'published {len(goals)} goals on {goal_topic}')
            for k, (x, y) in enumerate(goals):
                self.get_logger().info(f'goal {k}: x = {x:6.2f}  y = {y:6.2f}')
 
    rclpy.init()
    rclpy.spin(GoalNode())                                            # keep spinning so the latched goals stay available
 
 
# ---------------------------------------------------------------- command line
 
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', help='JSON file with bounds, obstacles, robot_size, start (see world_example.json)')
    p.add_argument('-n', '--num-goals', type=int, default=5)
    p.add_argument('--bounds', type=float, nargs=4, metavar=('X_MIN', 'X_MAX', 'Y_MIN', 'Y_MAX'))
    p.add_argument('--robot-size', type=float, nargs=2, metavar=('LENGTH', 'WIDTH'))
    p.add_argument('--start', type=float, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--no-reachability', action='store_true', help='only check collisions, not connection to start')
    p.add_argument('--min-sep', type=float, default=0.0, help='min distance between goals [m]')
    p.add_argument('--min-start-dist', type=float, default=0.0, help='min distance from start [m]')
    p.add_argument('--margin', type=float, default=0.0, help='extra clearance on top of the robot radius [m]')
    p.add_argument('--radius-mode', choices=['circumscribed', 'inscribed'], default='circumscribed')
    p.add_argument('--resolution', type=float, default=0.1, help='grid cell size [m]')
    p.add_argument('--seed', type=int)
    p.add_argument('--out', help='save goals to .json or .csv')
    p.add_argument('--plot', nargs='?', const='', help='show a plot, or save it to the given file')
    p.add_argument('--ros', action='store_true',
                   help='run as ROS2 node: obstacles and start from topics, goals published as PoseArray')
    p.add_argument('--obstacle-topic', default='/obstacles', help='visualization_msgs/MarkerArray')
    p.add_argument('--odom-topic', default='/car/odom', help='nav_msgs/Odometry, gives the start')
    p.add_argument('--topic', default='/goals', help='where the goals are published')
    p.add_argument('--frame-id', default='odom')
    p.add_argument('--wait', type=float, default=5.0, help='[s] to wait for topics before using the json')
    args = p.parse_args()
 
    # Config file first, then command line values override it
    cfg = {'bounds': [-5, 5, -5, 5], 'obstacles': [], 'robot_size': [0.5, 0.3], 'start': [0.0, 0.0]}
    if args.config:
        with open(args.config) as f:
            cfg.update(json.load(f))
    for key in ('bounds', 'robot_size', 'start'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
 
    gen_kwargs = dict(reachable=not args.no_reachability, min_sep=args.min_sep,
                      min_start_dist=args.min_start_dist, margin=args.margin,
                      radius_mode=args.radius_mode, resolution=args.resolution, seed=args.seed)
 
    if args.ros:                                                      # obstacles + start come from ROS topics
        run_ros(args.num_goals, cfg, gen_kwargs, args.obstacle_topic, args.odom_topic,
                args.topic, args.frame_id, args.wait)
        return
 
    goals = generate_goals(args.num_goals, cfg['bounds'], cfg['obstacles'], cfg['robot_size'], cfg['start'],
                           **gen_kwargs)
 
    for k, (x, y) in enumerate(goals):
        print(f'goal {k}: x = {x:6.2f}  y = {y:6.2f}')
    if args.out:
        if args.out.endswith('.csv'):
            np.savetxt(args.out, goals, delimiter=',', header='x,y', comments='', fmt='%.4f')
        else:
            with open(args.out, 'w') as f:
                json.dump({'goals': goals.round(4).tolist()}, f, indent=2)
    if args.plot is not None:
        plot_goals(goals, cfg['bounds'], cfg['obstacles'], cfg['robot_size'], cfg['start'],
                   args.radius_mode, args.margin, path=args.plot or None)
 
 
if __name__ == '__main__':
    main()
 