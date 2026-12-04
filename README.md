# PDM-Group-35

<h2>Student names and numbers</h2>
Ruben Gauthier-Lafaye: 6051138 <br>
Melihcan Balasar: 5522889 <br>
Twan Kok: XXXXXXXX <br>
Christiaan Peppelman: XXXXXXX

<h2>Description</h2>
Repository for all code and miscellaneous files created for the MSc Robotics Planning &amp; Decision-making project by Group 35.

<h2>Worlds</h2>

Obstacles, start and goal of every stage are defined only in `planner/scenarios.py`. The Gazebo worlds are generated from it, and the planner will read the
same scenarios (not connected yet).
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

<h2>Copied resources</h2>
[Placeholder text]

<h2>Acknowledgment of AI tools</h2>
[Placeholder text]


