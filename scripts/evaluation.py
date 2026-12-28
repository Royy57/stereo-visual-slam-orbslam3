# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare a left-camera trajectory with EuRoC or KITTI ground truth."""
import copy
import re
from pathlib import Path

import numpy as np
from evo.core import geometry, metrics, sync
from evo.core.trajectory import PoseTrajectory3D

KITTI_LENGTHS = range(100, 900, 100)  # metres
KITTI_STEP = 10  # frames between segment starts


def read_tum(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.size == 0:
        raise ValueError(f"empty trajectory: {path}")
    return PoseTrajectory3D(rows[:, 1:4], rows[:, [7, 4, 5, 6]], rows[:, 0])


def read_extrinsic(sensor_yaml):
    """T_BS: pose of the sensor in the body (IMU) frame."""
    text = Path(sensor_yaml).read_text()
    match = re.search(r"T_BS:.*?data:\s*\[(.*?)\]", text, re.S)
    if not match:
        raise ValueError(f"no T_BS in {sensor_yaml}")
    return np.array([float(x) for x in match.group(1).split(",")]).reshape(4, 4)


def body_to_camera(body, t_bs):
    """Convert world-to-body poses T_WB into camera poses T_WC = T_WB * T_BS."""
    return PoseTrajectory3D(poses_se3=[pose @ t_bs for pose in body.poses_se3],
                            timestamps=body.timestamps)


def read_euroc_truth(sequence):
    mav = Path(sequence) / "mav0"
    rows = np.loadtxt(mav / "state_groundtruth_estimate0/data.csv", delimiter=",", ndmin=2)
    body = PoseTrajectory3D(rows[:, 1:4], rows[:, 4:8], rows[:, 0] / 1e9)
    return body_to_camera(body, read_extrinsic(mav / "cam0/sensor.yaml"))


def read_kitti_truth(poses_file, times_file):
    """KITTI poses are already those of the left grayscale camera, one per frame."""
    rows = np.loadtxt(poses_file, ndmin=2)
    times = np.loadtxt(times_file, ndmin=1)
    if rows.shape[1] != 12 or len(rows) != len(times):
        raise ValueError(f"{poses_file}: {rows.shape} does not match {len(times)} timestamps")
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows.reshape(-1, 3, 4)
    return PoseTrajectory3D(poses_se3=list(poses), timestamps=times)


def absolute_error(truth, estimate, max_diff=0.003):
    """ATE after rigid SE(3) alignment. Scale is fitted only as a check."""
    ref, est = sync.associate_trajectories(truth, estimate, max_diff=max_diff)
    scale = geometry.umeyama_alignment(est.positions_xyz.T, ref.positions_xyz.T, True)[2]
    est = copy.deepcopy(est)
    est.align(ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, est))
    return {"ate_rmse_m": float(ape.get_statistic(metrics.StatisticsType.rmse)),
            "ate_max_m": float(ape.get_statistic(metrics.StatisticsType.max)),
            "scale_check": float(scale),
            "frames_compared": int(ref.num_poses),
            "path_length_m": float(ref.path_length)}


def kitti_relative_error(truth, estimate, max_diff=0.003):
    """Relative errors as defined by the KITTI odometry development kit.

    Averaged over all segments of 100 to 800 m. Segments whose first or last
    frame was not tracked are counted but cannot be scored.
    """
    poses = {}
    for stamp, pose in zip(estimate.timestamps, estimate.poses_se3):
        i = int(np.argmin(np.abs(truth.timestamps - stamp)))
        if abs(truth.timestamps[i] - stamp) <= max_diff:
            poses[i] = pose
    ref = truth.poses_se3
    distance = np.concatenate(
        [[0], np.cumsum(np.linalg.norm(np.diff(truth.positions_xyz, axis=0), axis=1))])
    translation, rotation, skipped = [], [], 0
    for first in range(0, len(ref), KITTI_STEP):
        for length in KITTI_LENGTHS:
            last = int(np.searchsorted(distance, distance[first] + length, side="right"))
            if last >= len(ref):
                continue
            if first not in poses or last not in poses:
                skipped += 1
                continue
            motion_ref = np.linalg.inv(ref[first]) @ ref[last]
            motion_est = np.linalg.inv(poses[first]) @ poses[last]
            error = np.linalg.inv(motion_est) @ motion_ref
            translation.append(np.linalg.norm(error[:3, 3]) / length)
            cosine = np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1)
            rotation.append(np.degrees(np.arccos(cosine)) / length)
    if not translation:
        return {"segments": 0, "segments_skipped": skipped}
    return {"rel_translation_percent": float(np.mean(translation) * 100),
            "rel_rotation_deg_per_100m": float(np.mean(rotation) * 100),
            "segments": len(translation), "segments_skipped": skipped}
