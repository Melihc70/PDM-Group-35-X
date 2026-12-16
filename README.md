# PDM-Group-35

<h2>Student names and numbers</h2>
Ruben Gauthier-Lafaye: 6051138 <br>
Melihcan Balasar: 5522889 <br>
Twan Kok: 5341612 <br>
Christiaan Peppelman: 5761239

<h2>Description</h2>
Repository for all code and miscellaneous files created for the MSc Robotics Planning &amp; Decision-making project by Group 35.

<h2>Worlds</h2>

Obstacles, start and goal of every stage are defined only in `planner/scenarios.py`. The Gazebo worlds are generated from it, and the planner reads the
same scenarios, so it plans in the same room the car drives in.
The `.world` files in `worlds/` are generated from it: **never edit a `.world` file by hand**, change `scenarios.py` and regenerate.

Generate a world (inside `pixi shell`, from the repo root):
```bash
python worlds/make_world.py stage2           # -> worlds/stage2.world
python worlds/make_world.py stage3 <seed>    # -> worlds/stage3_seed<seed>.world (random obstacles, seed default 0)
python worlds/make_world.py stage4 <seed>    # -> worlds/stage4_seed<seed>.world (closed 10x10 m room, hidden target with detection radius)
```

Open a world:
```bash
gazebo worlds/<name>.world                                                  # just to look at it
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/<name>.world     # when the car must be driven by a ROS node
```

The view is top-down (orthographic) with +x to the right and +y up. Red: obstacles, blue: the car
(yellow strip = front), green disc: the goal.

<h2>Run the planner in Gazebo</h2>

Two terminals, both inside `pixi shell`, from the repo root (restart Gazebo before every run, so the car is back at the start):
```bash
# terminal 1: the world
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage1.world
# terminal 2: the MPC controller
python planner/controller_node.py --ros-args -p scenario:=stage1 -p use_sim_time:=true
```

ROS parameters of `controller_node.py`:
- `scenario` (default `stage1`): which room from `planner/scenarios.py` to plan in; must match the world opened in terminal 1.
- `seed` (default `0`): only for `stage3` / `stage4`, must match the seed of the world file.
- `compensate_delay` (default `true`): start the MPC from the state predicted at the moment the new command takes effect
  (the old command keeps driving the car while the MPC solves). Set to `false` to compare.
- `use_sim_time:=true`: use Gazebo's clock, needed for correct times and state ages in the report.

At the goal the node prints a run report (completion time, solve times, state age, direction changes,
closest distance to an obstacle). The driven path is saved to `~/pdm_runs/<scenario>_gazebo.csv` (outside the repo).

Stage 2 example: open `worlds/stage2.world` and use `-p scenario:=stage2`.

Stage 4 (frontier search for the hidden target; report with legs, driven length, explored %, plot `~/pdm_runs/stage4_seed0_gazebo.png`):
```bash
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage4_seed0.world
python planner/controller_node.py --ros-args -p scenario:=stage4 -p seed:=0 -p use_sim_time:=true
```

Stage 5 (two cars, distributed MPC with a robot-robot constraint; report with arrival times and the closest
distance between the cars, plot `~/pdm_runs/stage5_gazebo.png`):
```bash
python worlds/make_world.py stage5
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage5.world
python planner/dmpc_node.py --ros-args -p use_sim_time:=true          # -p avoid:=false: without the constraint
```
Offline: `python planner/dmpc.py`.

Stage 6 (four cars search together for the hidden target: frontier exploration + distributed MPC; report with the
car that found it, explored %, legs, closest distances; plot `~/pdm_runs/stage6_seed0_gazebo.png`):
```bash
python worlds/make_world.py stage6 0
ros2 launch gazebo_ros gazebo.launch.py world:=$PWD/worlds/stage6_seed0.world
python planner/dmpc_node.py --ros-args -p scenario:=stage6 -p seed:=0 -p use_sim_time:=true
```
Offline (stage 5 and stage 6 with 1, 2 and 4 cars, seeds 0-9): `python planner/dmpc.py`.

Offline test (no Gazebo): `python planner/test_mpc.py`.

<h2>Copied resources</h2>
[Placeholder text]

<h2>Acknowledgment of AI tools</h2>
[Placeholder text]


