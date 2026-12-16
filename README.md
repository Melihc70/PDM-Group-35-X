# PDM-Group-35

<h2>Student names and numbers</h2>
Ruben Gauthier-Lafaye: 6051138 <br>
Melihcan Balasar: 5522889 <br>
Twan Kok: 5341612 <br>
Christiaan Peppelman: 5761239

<h2>Description</h2>
Repository for all code and miscellaneous files created for the MSc Robotics Planning &amp; Decision-making project by Group 35.
Cars with a kinematic bicycle model search a room with convex obstacles for a hidden target. Every car is driven by its
own MPC (distributed MPC); the cars share their plans and one map of the explored area.

The project is built in stages; every stage still runs:

| Stage | What it adds | World | Seeds |
|---|---|---|---|
| 1 | one car, MPC around one block to a goal | `stage1.world` | - |
| 2 | several blocks | `stage2.world` | - |
| 3 | random convex obstacles | `stage3_seed<seed>.world` | yes |
| 4 | one car searches a closed room for a hidden target (frontier exploration) | `stage4_seed<seed>.world` | yes |
| 5 | two cars on crossing paths, robot-robot constraint (distributed MPC) | `stage5.world` | - |
| 6 | four cars search the room together | `stage6_seed<seed>.world` | yes |
| large | like stage 6, but a 20 x 20 m room with 30 obstacles (time limit 300 s) | `large_seed<seed>.world` | yes |

Baseline: every search stage can also run with a random walk instead of frontier exploration (`explore` parameter):
the car drives to a random reachable point, then to the next one, without using the explored map.

<h2>Code</h2>

| File | What it does |
|---|---|
| `planner/model.py` | kinematic bicycle model: continuous model, Euler step, linearisation |
| `planner/obstacles.py` | convex polygons and distances |
| `planner/scenarios.py` | every stage's room: obstacles, starts, goals or hidden target |
| `planner/mpc.py` | the MPC (a QP solved with CVXPY + Clarabel) |
| `planner/search.py` | grid map, explored area, frontiers, breadth-first search, route choice |
| `planner/fleet.py` | one control step for all cars: goal or route, back-up when stuck, each car's MPC |
| `planner/results.py` | metrics and plots |
| `planner/simulate.py` | offline simulation of every stage (the model is the real car) |
| `planner/controller_node.py` | ROS 2 node that drives the cars in Gazebo with the same `fleet.py` |
| `worlds/make_world.py` | writes a Gazebo world from `scenarios.py` |

Rooms are defined only in `planner/scenarios.py`. The `.world` files are generated from it: never edit them by hand.

<h2>Setup</h2>
Everything runs inside the pixi environment, from the repo root:
```bash
cd PDM-Group-35
pixi install        # once
pixi shell          # in every terminal
```

<h2>Offline (no Gazebo)</h2>
```bash
python planner/simulate.py              # all stages (a few minutes)
python planner/simulate.py stage4       # one part: stage1-3, stage4, stage5, stage6, baseline or large
python planner/simulate.py baseline     # random walk vs frontier, 1 and 4 cars, same stage 6 rooms
python planner/simulate.py large        # the same comparison in the large rooms (about 30-40 minutes)
python planner/scenarios.py             # clearance checks of every room
python planner/model.py                 # model check (turning circle, linearisation)
```
Tables are printed; plots go to `~/pdm_runs/`.

<h2>Gazebo</h2>
Two terminals, both in `pixi shell` at the repo root. Restart Gazebo before every run so the cars are back at their starts.
```bash
# terminal 1: the world
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage4_seed0.world
# terminal 2: the planner
python planner/controller_node.py --ros-args -p scenario:=stage4 -p seed:=0 -p use_sim_time:=true
```
`scenario` and `seed` must match the world of terminal 1:

| Stage | World (terminal 1) | Parameters (terminal 2) |
|---|---|---|
| 1 | `stage1.world` | `-p scenario:=stage1` |
| 2 | `stage2.world` | `-p scenario:=stage2` |
| 3 | `stage3_seed0.world` | `-p scenario:=stage3 -p seed:=0` |
| 4 | `stage4_seed0.world` | `-p scenario:=stage4 -p seed:=0` |
| 5 | `stage5.world` | `-p scenario:=stage5` |
| 6 | `stage6_seed0.world` | `-p scenario:=stage6 -p seed:=0` |
| large | `large_seed0.world` | `-p scenario:=large -p seed:=0` (scroll out once to see the whole room) |

Always add `-p use_sim_time:=true`. Other parameters:
- `avoid` (default `true`): robot-robot constraint between the cars; `false` to compare (stage 5).
- `compensate_delay` (default `true`): start the MPC from the state predicted for the moment the new command takes effect; `false` to compare.
- `explore` (default `frontier`): `random` for the random-walk baseline (stages 4 and 6).
- `cars` (default `4`, stage 6 and large only): number of cars. The world must have the same number of cars:
  `python worlds/make_world.py stage6 <seed> <cars>` writes `worlds/stage6_seed<seed>_<cars>cars.world`.

Compare the algorithms in the same room, e.g. stage 6 seed 3:
```bash
python worlds/make_world.py stage6 3 1                                                      # one-car world
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage6_seed3_1cars.world
python planner/controller_node.py --ros-args -p scenario:=stage6 -p seed:=3 -p cars:=1 -p explore:=random -p use_sim_time:=true
```
The same world with `-p explore:=frontier` gives MPC + frontier; `stage6_seed3.world` without `cars` gives the four-car runs.

Another seed (stages 3, 4, 6 and large): generate its world first, then use the same seed in terminal 2:
```bash
python worlds/make_world.py stage6 3    # -> worlds/stage6_seed3.world
```
Only seed 0 is in git; other seeds are generated when needed.

At the end the node prints a run report (result, time, explored area, distances to obstacles, walls and other cars,
direction changes, back-ups, computation time) and saves `~/pdm_runs/<world name>_gazebo.csv` and `.png`.
If Gazebo says "Address already in use", an old Gazebo is still running: `pkill -9 -f gzserver; pkill -9 -f gzclient`.

<h2>Copied resources</h2>
[Placeholder text]

<h2>Acknowledgment of AI tools</h2>
[Placeholder text]
