# Stereo visual SLAM for localization and mapping with ORB-SLAM3

A car drives through a town with nothing but a stereo camera. This project runs [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) on the images in real time, builds an occupancy map from stereo depth, and lets ROS 2 Nav2 plan paths on that map.

![Animation: the map grows while the car drives, a loop closure repairs a doubled wall, and Nav2 plans three paths](docs/figures/demo_kitti05.gif)

*KITTI 05, 2.2 km, one recorded run, played at about 28 times real speed and slowed down at the loop closure. Black is occupied, white is free, grey is unknown. Camera images: KITTI, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).*

## Results

**Nav2 plans on the finished map.** After the drive, it finds paths from the vehicle back to three places along the route, without crossing an occupied cell.

![Occupancy map of KITTI 05 with the driven route and three Nav2 paths](docs/figures/nav_paths_kitti05.png)

**Loop closures repair the map.** When ORB-SLAM3 recognizes a place, it corrects the past trajectory, and the map is rebuilt from the corrected poses. Here drift had drawn one wall twice, about 3 m apart.

![The same street before and after loop closure](docs/figures/loop_closure_kitti05.png)

**Parked cars and house fronts end up where the camera sees them.** The numbers mark the same objects in the image and in the map: a van (1), a house front (2) and two parked cars (3, 4).

![Occupied map cells projected into the camera image](docs/figures/camera_to_map_kitti07.png)

**The trajectory stays close to ground truth.** ATE is the absolute trajectory error (RMSE) after rigid alignment, without fitting scale. Each panel shows the run closest to the median, out of 5 runs for 00 and 05 and 10 for 07. The runs for 00 and 05 were made before my fix to ORB-SLAM3's loop closing (see [How it works](#how-it-works)), those for 07 after it.

![SLAM trajectories and ground truth on KITTI 00, 05 and 07](docs/figures/trajectories_kitti.png)

In these runs every KITTI frame was tracked, in about 21 to 23 ms (median) on a laptop CPU (AMD Ryzen 9 5900HX). The camera delivers a frame every 100 ms.

## Installation

Developed on Ubuntu 22.04 (under WSL2) with ROS 2 Humble. No GPU or display is needed.

1. Install the system packages:

   ```bash
   sudo apt install git cmake g++ python3-venv libopencv-dev libeigen3-dev \
     libboost-serialization-dev libssl-dev libglew-dev libgl1-mesa-dev
   ```

2. For the ROS 2 part, [install ROS 2 Humble](https://docs.ros.org/en/humble/Installation.html), then:

   ```bash
   sudo apt install python3-colcon-common-extensions libyaml-cpp-dev \
     ros-humble-cv-bridge ros-humble-message-filters ros-humble-tf2-eigen ros-humble-tf2-ros \
     ros-humble-diagnostic-msgs ros-humble-rviz2 ros-humble-nav2-planner \
     ros-humble-nav2-navfn-planner ros-humble-nav2-costmap-2d \
     ros-humble-nav2-lifecycle-manager ros-humble-nav2-msgs
   ```

3. From the root of this repository, fetch, patch and build ORB-SLAM3 and Pangolin, then build the tools. ORB-SLAM3 needs more than 1 GB of free memory per compile job, so lower `JOBS` if memory is short.

   ```bash
   JOBS=2 scripts/setup_dependencies.sh
   cmake -S . -B build && cmake --build build -j 2
   python3 -m venv .venv && .venv/bin/pip install evo==1.38.0
   ```

4. Build the ROS 2 package:

   ```bash
   source /opt/ros/humble/setup.bash
   MAKEFLAGS=-j2 colcon build --base-paths ros2 --build-base build/ros --install-base install
   source install/setup.bash
   ```

## Datasets

Nothing is downloaded automatically.

- **[KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)** (registration required): the grayscale images, the calibration files and the ground-truth poses.
- **[EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/)**: sequences in the ASL folder format, not the ROS bags.

```text
datasets/
  kitti/
    poses/07.txt
    sequences/07/      calib.txt, times.txt, image_0/, image_1/
  euroc/
    MH_01_easy/mav0/   cam0/, cam1/, state_groundtruth_estimate0/, ...
```

## Usage

Run everything from the root of the repository. Output folders must be new or empty.

**SLAM, mapping and Nav2 on a KITTI drive.** Add `rviz:=true` to watch.

```bash
ros2 launch stereo_slam_ros nav.launch.py sequence:=datasets/kitti/sequences/07 output:=runs/nav/07
```

The result folder holds the trajectory (`slam/`), the map in Nav2's format (`map/`) and the planned paths (`plans/`).

**SLAM only, through ROS 2**

```bash
ros2 launch stereo_slam_ros slam.launch.py dataset:=euroc sequence:=datasets/euroc/MH_01_easy output:=runs/ros/MH_01
```

**SLAM without ROS**

```bash
build/stereo_runner --vocabulary third_party/ORB_SLAM3/Vocabulary/ORBvoc.txt \
  --settings third_party/ORB_SLAM3/Examples/Stereo/KITTI04-12.yaml \
  --dataset kitti --sequence datasets/kitti/sequences/07 --output runs/kitti_07
```

**Benchmark.** Repeats each sequence five times in real time and scores it against ground truth. An interrupted benchmark continues with the same command.

```bash
.venv/bin/python scripts/benchmark.py --dataset kitti --root datasets/kitti --sequences 05 07 --output runs/baseline
```

The figures above come from `scripts/make_figures.py` and the animation from `scripts/make_animation.py`. Both list the saved runs they need.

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

- **Localization.** ORB-SLAM3 tracks the camera, closes loops and optimizes the map. The SLAM node takes the place of AMCL in Nav2. Loop corrections go into `map -> odom`, so `odom -> base_link` stays smooth.
- **Mapping.** ORB-SLAM3's own map is a sparse point cloud, too thin for navigation. The mapper computes dense stereo depth, fits the road plane, and marks the visible road as free and anything 0.3 to 2 m above it as occupied. It keeps every scan, so the grid can be rebuilt after a loop closure.
- **Planning.** Nav2's Navfn planner searches the grid, with a safety margin around obstacles.

**What is ORB-SLAM3 and what is mine.** Tracking, loop closing and bundle adjustment are ORB-SLAM3's work, and I use its settings unchanged apart from a number format that stopped the KITTI 00 to 02 file from loading. This repository adds the headless runner, the benchmark, the ROS 2 nodes, the occupancy mapper and the Nav2 setup.

I also apply a [patch](patches/orbslam3-headless.patch) to ORB-SLAM3. Most of it covers building with C++17, running without a display, shutting down cleanly and reading live results. One part changes its loop-closing code: a keyframe pose is now updated while the map is locked. Without this, a loop correction sometimes ended up in the pose of a single frame and made the trajectory jump by about 3 m.

## Limitations

- **Recorded drives only.** The data cannot react to commands, so this shows localization, mapping and path planning, not closed-loop driving. The paths are planned after the drive.
- **Fast motion.** On EuRoC V2_03_difficult, tracking is lost for part of the flight.
- **EuRoC accuracy.** My errors on the three EuRoC sequences I tested are higher than those in the ORB-SLAM3 paper. I do not know why.
- **Moving cars** can leave traces in the map, and a car waiting at a junction is mapped as an obstacle.
- **The mapper assumes a road vehicle.** It uses KITTI's camera height and a nearly flat road, and has only been tested on KITTI 05 and 07.

## Licence and credits

The code is released under the [GPL-3.0](LICENSE), as is ORB-SLAM3, which it links to.

- C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel and J. D. Tardós, *ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM*, IEEE Transactions on Robotics, 2021.
- A. Geiger, P. Lenz and R. Urtasun, *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012. The camera images above are from KITTI, licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), not the GPL.
- M. Burri et al., *The EuRoC micro aerial vehicle datasets*, International Journal of Robotics Research, 2016.
- Trajectory evaluation uses [evo](https://github.com/MichaelGrupp/evo).
