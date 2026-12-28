#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Score the output folder of slam.launch.py against ground truth.

  scripts/evaluate_ros_run.py --dataset kitti --root datasets/kitti --sequence 07 runs/ros/07
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from evo.core import sync
from evo.core.trajectory import PoseTrajectory3D

import evaluation

KITTI_TIME_OFFSET = 1000.0  # as in slam.launch.py


def read(path, offset):
    t = evaluation.read_tum(path)
    return PoseTrajectory3D(t.positions_xyz, t.orientations_quat_wxyz, t.timestamps - offset)


def step_errors(truth, estimate):
    """Translation error of the motion between consecutive frames."""
    ref, est = sync.associate_trajectories(truth, estimate, max_diff=0.003)
    errors = []
    for i in range(ref.num_poses - 1):
        a = np.linalg.inv(ref.poses_se3[i]) @ ref.poses_se3[i + 1]
        b = np.linalg.inv(est.poses_se3[i]) @ est.poses_se3[i + 1]
        errors.append(np.linalg.norm((np.linalg.inv(a) @ b)[:3, 3]))
    return np.array(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=("euroc", "kitti"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.dataset == "kitti":
        folder, offset = args.root / "sequences" / args.sequence, KITTI_TIME_OFFSET
        truth = evaluation.read_kitti_truth(args.root / "poses" / f"{args.sequence}.txt",
                                            folder / "times.txt")
        available = len(list((folder / "image_0").glob("*.png")))
    else:
        folder, offset = args.root / args.sequence, 0.0
        truth = evaluation.read_euroc_truth(folder)
        available = len(list((folder / "mav0/cam0/data").glob("*.png")))

    with open(args.run / "frames.csv") as file:
        frames = list(csv.DictReader(file))
    tracked = sum(f["state"] == "OK" for f in frames)
    times = np.array([float(f["track_ms"]) for f in frames])
    print(f"stereo pairs in the dataset {available}, processed {len(frames)}, tracked {tracked}")
    print(f"tracking time median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms, "
          f"max {times.max():.1f} ms")
    for name, label in (("camera_trajectory", "final, corrected"), ("live_trajectory", "live, map frame"),
                        ("odom_trajectory", "live, odom frame")):
        trajectory = read(args.run / f"{name}.txt", offset)
        steps = step_errors(truth, trajectory)
        ate = evaluation.absolute_error(truth, trajectory)["ate_rmse_m"]
        print(f"{label:17s} ATE {ate:.3f} m, largest frame-to-frame error {steps.max():.2f} m")
    print((args.run / "place_recognitions.csv").read_text().strip())


if __name__ == "__main__":
    main()
