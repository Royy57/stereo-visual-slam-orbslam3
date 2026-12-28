# Stereo visual SLAM for localization and mapping with ORB-SLAM3

[ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) localizes a car from stereo images in real time, stereo depth builds an occupancy map, and ROS 2 Nav2 plans paths on it.

![Animation: the map grows while the car drives, a loop closure repairs a doubled wall, and Nav2 plans three paths](docs/figures/demo_kitti05.gif)

*KITTI 05, 2.2 km, about 28 times real speed. Black is occupied, white is free, grey is unknown. Camera images: KITTI, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).*

## Results

**Nav2 plans on the finished map**, from the vehicle back to three places along the route.

![Occupancy map of KITTI 05 with the driven route and three Nav2 paths](docs/figures/nav_paths_kitti05.png)

**Loop closures repair the map.** Drift had drawn one wall twice, about 3 m apart.

![The same street before and after loop closure](docs/figures/loop_closure_kitti05.png)

**Mapped obstacles match the image:** a van (1), a house front (2) and two parked cars (3, 4).

![Occupied map cells projected into the camera image](docs/figures/camera_to_map_kitti07.png)

**The trajectory stays close to ground truth.** Each panel shows the run closest to the median error (ATE) of 5 runs (00, 05) or 10 runs (07). The 00 and 05 runs predate my [loop-closing fix](#how-it-works).

![SLAM trajectories and ground truth on KITTI 00, 05 and 07](docs/figures/trajectories_kitti.png)

Tracking takes about 21 to 23 ms per frame (median) on a laptop CPU (Ryzen 9 5900HX); KITTI delivers a frame every 100 ms.

## Installation

Developed on Ubuntu 22.04 (WSL2) with [ROS 2 Humble](https://docs.ros.org/en/humble/Installation.html). No GPU or display is needed.

```bash
# System packages
sudo apt install git cmake g++ python3-venv libopencv-dev libeigen3-dev \
  libboost-serialization-dev libssl-dev libglew-dev libgl1-mesa-dev \
  python3-colcon-common-extensions libyaml-cpp-dev \
  ros-humble-cv-bridge ros-humble-message-filters ros-humble-tf2-eigen ros-humble-tf2-ros \
  ros-humble-diagnostic-msgs ros-humble-rviz2 ros-humble-nav2-planner \
  ros-humble-nav2-navfn-planner ros-humble-nav2-costmap-2d \
  ros-humble-nav2-lifecycle-manager ros-humble-nav2-msgs

# ORB-SLAM3, Pangolin and the tools (lower JOBS if memory is short)
JOBS=2 scripts/setup_dependencies.sh
cmake -S . -B build && cmake --build build -j 2
python3 -m venv .venv && .venv/bin/pip install evo==1.38.0

# ROS 2 package
source /opt/ros/humble/setup.bash
MAKEFLAGS=-j2 colcon build --base-paths ros2 --build-base build/ros --install-base install
source install/setup.bash
```

## Datasets

Download these yourself and keep their folder structure:

- [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (grayscale images, calibration, poses) into `datasets/kitti/`, giving `sequences/07/` and `poses/07.txt`
- [EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/) (ASL format, not ROS bags) into `datasets/euroc/`, giving `MH_01_easy/mav0/`

## Usage

Run from the repository root. Output folders must be new or empty.

```bash
# SLAM, mapping and Nav2 (add rviz:=true to watch)
ros2 launch stereo_slam_ros nav.launch.py sequence:=datasets/kitti/sequences/07 output:=runs/nav/07

# SLAM only
ros2 launch stereo_slam_ros slam.launch.py dataset:=euroc sequence:=datasets/euroc/MH_01_easy output:=runs/ros/MH_01

# Benchmark without ROS: five runs per sequence, scored against ground truth
.venv/bin/python scripts/benchmark.py --dataset kitti --root datasets/kitti --sequences 05 07 --output runs/baseline
```

## How it works

```mermaid
flowchart LR
  D[Dataset player] -->|stereo images| S[SLAM node<br/>ORB-SLAM3]
  D -->|stereo images| M[Occupancy mapper]
  S -->|corrected path| M
  S -->|map → odom → base_link| N[Nav2 planner]
  M -->|occupancy grid| N
  N --> P[Paths]
```

- **Localization:** ORB-SLAM3 replaces AMCL. Loop corrections go into `map -> odom`, so `odom -> base_link` stays smooth.
- **Mapping:** dense stereo depth marks the road as free and anything 0.3 to 2 m above it as occupied. The grid is rebuilt after each loop closure.
- **Planning:** Nav2's Navfn planner searches the grid, keeping a margin around obstacles.

Tracking, loop closing and bundle adjustment are ORB-SLAM3's work. I added the headless runner, benchmark, ROS 2 nodes, occupancy mapper and Nav2 setup. My [patch](patches/orbslam3-headless.patch) makes ORB-SLAM3 build and run headless, and fixes a locking error in its loop closing that sometimes made the trajectory jump by about 3 m.

## Limitations

- Recorded drives cannot react to commands, so this is not closed-loop driving. Paths are planned after the drive.
- Tracking is lost for part of the fast EuRoC flight V2_03_difficult.
- My errors on the three EuRoC sequences I tested are higher than in the ORB-SLAM3 paper, for reasons I have not found.
- Moving or waiting cars can leave obstacles in the map.
- The mapper assumes KITTI's camera height and a nearly flat road, and is only tested on KITTI 05 and 07.

## Licence and credits

[GPL-3.0](LICENSE), like ORB-SLAM3, which this code links to. The KITTI images are [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3): Campos et al., IEEE Transactions on Robotics, 2021
- [KITTI](https://www.cvlibs.net/datasets/kitti/): Geiger et al., CVPR 2012
- [EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/): Burri et al., International Journal of Robotics Research, 2016
- [evo](https://github.com/MichaelGrupp/evo) for trajectory evaluation
