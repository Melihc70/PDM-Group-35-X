import numpy as np
from mpc import N, initial_guess, refine_guess, solve_mpc, shift
from scenarios import R_D, GOAL_TOL
from obstacles import point_polygon_distance
from search import make_grid, mark_explored, choose_route, random_route, follow_point, REACH

# ---- settings ----
GOAL_T_MAX = 30.0
SEARCH_T_MAX = 120.0
MPC_OBSTACLES = 6
STALL_TICKS = 20
STALL_DISTANCE = 0.05
BACKUP_TICKS = 10
BACKUP_DISTANCE = 1.0


# ---- small helpers ----

def standing_plan(x):
    return np.tile(x[:, None], (1, N + 1))


def stalled(positions):
    if len(positions) < STALL_TICKS:
        return False
    recent = np.array(positions[-STALL_TICKS:])
    return np.max(np.linalg.norm(recent - recent[-1], axis=1)) < STALL_DISTANCE


def backup_point(x):
    return x[:2] - BACKUP_DISTANCE * np.array([np.cos(x[2]), np.sin(x[2])])


# ---- all cars together ----

class Fleet:
    def __init__(self, scenario, avoid=True, explore="frontier"):
        self.scenario = scenario
        self.avoid = avoid
        self.explore = explore
        self.rng = np.random.default_rng(0)
        self.obstacles = scenario["obstacles"]
        self.room = scenario.get("room")
        self.cars = range(len(scenario["starts"]))
        self.search_mode = "target" in scenario
        if self.search_mode:
            self.target = np.array(scenario["target"], dtype=float)
            self.X, self.Y, self.free = make_grid(scenario)
            self.explored = np.zeros_like(self.free)
            self.routes = [None for _ in self.cars]
            self.t_max = scenario.get("t_max", SEARCH_T_MAX)
        else:
            self.goals = [np.array(goal, dtype=float) for goal in scenario["goals"]]
            self.t_max = GOAL_T_MAX
        self.x_bars = None
        self.u_bars = None
        self.commands = [np.zeros(2) for _ in self.cars]
        self.arrival = [None for _ in self.cars]
        self.recents = [[] for _ in self.cars]
        self.backup_left = [0 for _ in self.cars]
        self.backups = [0 for _ in self.cars]
        self.legs = [0 for _ in self.cars]

    # ---- one control step ----

    def update(self, t, xs, x_plans):
        result = self.check_done(t, xs)
        if result is not None:
            return result
        goals = [self.car_goal(i, xs[i]) for i in self.cars]
        if any(goal is None for goal in goals):
            return "NO FRONTIER"
        if self.x_bars is None:
            self.first_guess(x_plans, goals)
        self.solve_all(xs, x_plans, goals)
        return None

    # ---- 1. is the run over? ----

    def check_done(self, t, xs):
        if self.search_mode:
            for x in xs:
                mark_explored(self.X, self.Y, self.explored, x[:2])
            seeing = [i for i in self.cars if np.linalg.norm(xs[i][:2] - self.target) <= R_D]
            if seeing:
                return f"FOUND by car {seeing[0]}"
        else:
            for i in self.cars:
                if self.arrival[i] is None and np.linalg.norm(xs[i][:2] - self.goals[i]) <= GOAL_TOL:
                    self.arrival[i] = t
            if all(a is not None for a in self.arrival):
                return "REACHED"
        if t >= self.t_max:
            return "TIMEOUT"
        return None

    # ---- 2. where should each car drive to? ----

    def car_goal(self, i, x):
        if not self.search_mode and self.arrival[i] is not None:
            return self.goals[i]
        p = x[:2]
        self.recents[i].append(p.copy())
        if self.backup_left[i] == 0 and stalled(self.recents[i]):
            self.backup_left[i] = BACKUP_TICKS
            self.backups[i] += 1
            self.recents[i] = []
        if self.backup_left[i] > 0:
            self.backup_left[i] -= 1
            return backup_point(x)
        if not self.search_mode:
            return self.goals[i]
        if self.routes[i] is None or np.linalg.norm(p - self.routes[i][-1]) <= REACH:
            if self.explore == "random":
                self.routes[i] = random_route(self.free, self.X, self.Y, x, self.scenario, self.rng)
            else:
                claimed = [self.routes[j][-1] for j in self.cars if j != i and self.routes[j] is not None]
                self.routes[i] = choose_route(self.free, self.explored, self.X, self.Y, x, self.scenario, claimed)
            if self.routes[i] is None:
                return None
            self.legs[i] += 1
        return follow_point(self.routes[i], p)

    # ---- 3. each car solves its own MPC ----

    def nearest_obstacles(self, x):
        if len(self.obstacles) <= MPC_OBSTACLES:
            return self.obstacles
        distances = [point_polygon_distance(x[:2], obstacle) for obstacle in self.obstacles]
        return [self.obstacles[k] for k in np.argsort(distances)[:MPC_OBSTACLES]]

    def other_plans(self, i, plans):
        if not self.avoid:
            return []
        return [plans[j] for j in self.cars if j != i]

    def first_guess(self, x_plans, goals):
        standing = [standing_plan(x)[:2] for x in x_plans]
        self.x_bars, self.u_bars = [], []
        for i in self.cars:
            x_bar, u_bar = initial_guess(x_plans[i])
            obstacles = self.nearest_obstacles(x_plans[i])
            x_bar, u_bar = refine_guess(x_plans[i], goals[i], x_bar, u_bar, obstacles, room=self.room,
                                        v_prev=self.commands[i][0], others=self.other_plans(i, standing))
            self.x_bars.append(x_bar)
            self.u_bars.append(u_bar)

    def solve_all(self, xs, x_plans, goals):
        shared_plans = [standing_plan(xs[i])[:2] if self.arrival[i] is not None else self.x_bars[i][:2].copy()
                        for i in self.cars]
        for i in self.cars:
            if self.arrival[i] is not None:
                self.commands[i] = np.zeros(2)
                continue
            u_opt, x_opt = solve_mpc(x_plans[i], goals[i], self.x_bars[i], self.u_bars[i],
                                     self.nearest_obstacles(xs[i]), room=self.room, v_prev=self.commands[i][0],
                                     others=self.other_plans(i, shared_plans))
            if u_opt is None:
                self.commands[i] = np.zeros(2)
                self.x_bars[i], self.u_bars[i] = initial_guess(xs[i])
                continue
            self.commands[i] = u_opt[:, 0]
            self.x_bars[i], self.u_bars[i] = shift(x_opt, u_opt)
