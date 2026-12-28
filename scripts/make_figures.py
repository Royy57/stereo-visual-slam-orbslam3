#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the README figures from saved runs.

  .venv/bin/python scripts/make_figures.py

Needs KITTI ground truth, the KITTI 07 images, and these results:
  runs/nav/05, runs/nav/07_2           nav.launch.py on KITTI 05 and 07
  runs/baseline/00, runs/baseline/05   scripts/benchmark.py
  runs/ros/kitti_07_lockfix_*          slam.launch.py on KITTI 07, repeated
"""
import argparse
import copy
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evo.core import sync
from evo.core.trajectory import PoseTrajectory3D
from matplotlib.colors import ListedColormap
from PIL import Image

import evaluation

INK, MUTED, BLUE, ORANGE, AQUA = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
MAP_COLORS = ListedColormap(["#191919", "#dcdcdc", "#ffffff"])  # occupied, unknown, free
KITTI_TIME_OFFSET = 1000.0  # as in slam.launch.py
CAMERA_HEIGHT = 1.65        # as in slam.launch.py

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.titlesize": 12,
                     "axes.titlelocation": "left", "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def load_map(folder):
    """Classes 0 occupied, 1 unknown, 2 free, with row 0 at the lowest y."""
    image = np.asarray(Image.open(folder / "map.pgm"))[::-1]
    text = (folder / "map.yaml").read_text()
    resolution = float(re.search(r"resolution: (\S+)", text)[1])
    origin = [float(v) for v in re.search(r"origin: \[(.*?)\]", text)[1].split(",")[:2]]
    return np.select([image == 0, image == 254], [0, 2], 1), resolution, np.array(origin)


def draw_map(ax, grid, thicken=1):
    cells, resolution, (x, y) = grid
    if thicken > 1:  # keep walls visible when the picture is smaller than the map
        h, w = (n // thicken * thicken for n in cells.shape)
        blocks = cells[:h, :w].reshape(h // thicken, thicken, w // thicken, thicken)
        cells, resolution = blocks.min(axis=(1, 3)), resolution * thicken
        free = blocks.max(axis=(1, 3)) == 2
        cells = np.where((cells == 1) & free, 2, cells)
    h, w = cells.shape
    ax.imshow(cells, cmap=MAP_COLORS, vmin=0, vmax=2, origin="lower", interpolation="nearest",
              extent=(x, x + w * resolution, y, y + h * resolution))
    ax.set(xlabel="x (m)", ylabel="y (m)")


def read_rows(path):
    with open(path) as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def nav_paths(args):
    run = args.runs / "nav/05"
    fig, ax = plt.subplots(figsize=(9, 9.6))
    draw_map(ax, load_map(run / "map"), thicken=3)
    route = read_rows(run / "map/poses.csv")
    ax.plot([r["x"] for r in route], [r["y"] for r in route], color=MUTED, lw=1.2, ls=(0, (4, 2)),
            label="driven route")
    summary = json.loads((run / "plans/summary.json").read_text())
    # The paths share streets: widest first, so that all three stay visible
    for i, color, width in ((3, AQUA, 6.5), (2, ORANGE, 4), (1, BLUE, 1.6)):
        path = np.loadtxt(run / f"plans/path_{i}.csv", delimiter=",", skiprows=1)
        ax.plot(*path.T, color=color, lw=width, solid_capstyle="round",
                label=f"Nav2 path to goal {i}, {summary['plans'][i - 1]['length_m']:.0f} m")
        goal = summary["plans"][i - 1]["goal"]
        ax.plot(*goal, "o", ms=11, color=color, mec="white", mew=2, zorder=5)
        ax.annotate(f"goal {i}", goal, xytext=(14, 0), textcoords="offset points", va="center",
                    weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ax.plot(*summary["robot"], "s", ms=10, color=INK, mec="white", mew=2, zorder=5)
    ax.annotate("vehicle", summary["robot"], xytext=(8, 24), textcoords="offset points",
                ha="right", weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 3, 2, 1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right",
              framealpha=1, edgecolor="#c8c8c8")
    ax.set_title("KITTI 05: Nav2 paths on the map built with ORB-SLAM3 poses", weight="bold")
    save(fig, args.output / "nav_paths_kitti05.png")


def loop_closure(args):
    folder = args.runs / "nav/05/map"
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), layout="constrained")
    for ax, source, title in ((axes[0], folder / "before_correction_2", "Before the loop closure"),
                              (axes[1], folder, "Final map, after all loop closures")):
        draw_map(ax, load_map(source))
        ax.set(xlim=(-8, 62), ylim=(-12, 14))
        ax.set_title(title)
    axes[0].annotate("the same wall twice", xy=(22, -4.4), xytext=(30, -9.5), color=INK,
                     weight="bold", va="center", bbox=dict(fc="white", ec=ORANGE, lw=1.5),
                     arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    fig.suptitle("KITTI 05: a street driven twice", weight="bold", x=0.01, ha="left")
    save(fig, args.output / "loop_closure_kitti05.png")


def camera_to_map(args, frame=800):
    run, sequence = args.runs / "nav/07_2", args.kitti / "sequences/07"
    grid = load_map(run / "map")
    cells, resolution, origin = grid
    stamp = np.loadtxt(sequence / "times.txt")[frame] + KITTI_TIME_OFFSET
    pose = min(read_rows(run / "map/poses.csv"), key=lambda r: abs(r["stamp"] - stamp))
    if abs(pose["stamp"] - stamp) > 0.01:
        raise SystemExit(f"error: the map has no scan of frame {frame}")
    calibration = next(line for line in open(sequence / "calib.txt") if line.startswith("P0"))
    p0 = np.array(calibration.split()[1:], float).reshape(3, 4)
    image = np.asarray(Image.open(sequence / f"image_0/{frame:06d}.png"))

    def project(x, y, height):
        """Vehicle frame, height above the road, to pixels."""
        road = pose["ground_height"] + pose["ground_slope_x"] * x + pose["ground_slope_y"] * y
        return (p0[0, 2] - p0[0, 0] * y / x,
                p0[1, 2] + p0[1, 1] * (CAMERA_HEIGHT - road - height) / x)

    # Occupied cells in the vehicle frame, only the nearest one in each direction
    d = np.argwhere(cells == 0)[:, ::-1] * resolution + origin + resolution / 2
    d -= [pose["x"], pose["y"]]
    c, s = np.cos(pose["yaw"]), np.sin(pose["yaw"])
    x, y = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    near = (x > 4) & (x < 20) & (np.abs(y) < 11)
    x, y = x[near], y[near]
    order = np.argsort(np.hypot(x, y))
    _, first = np.unique(np.round(np.degrees(np.arctan2(y, x))[order] * 2), return_index=True)
    x, y = x[order][first], y[order][first]

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.8), width_ratios=(2.9, 1),
                                      layout="constrained")
    left.imshow(image, cmap="gray", vmin=0, vmax=255)
    left.set_anchor("N")
    right.set_anchor("N")
    for a, b in zip(x, y):
        (u, v0), (_, v1) = project(a, b, 0), project(a, b, 0.8)
        left.plot([u, u], [v0, v1], color=ORANGE, lw=1.6, alpha=0.8)
    left.set(xlim=(0, image.shape[1]), ylim=(image.shape[0], 0), xticks=[], yticks=[])
    left.set_title("Left camera, with the nearest occupied map cells drawn 0.8 m high")

    # Map turned so that the driving direction points up
    h, w = cells.shape
    gx, gy = np.meshgrid(np.arange(-11, 11, 0.05), np.arange(-2, 22, 0.05))  # right, forward
    col = np.floor((pose["x"] + c * gy + s * gx - origin[0]) / resolution).astype(int)
    row = np.floor((pose["y"] + s * gy - c * gx - origin[1]) / resolution).astype(int)
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    view = np.where(inside, cells[row.clip(0, h - 1), col.clip(0, w - 1)], 1)
    right.imshow(view, cmap=MAP_COLORS, vmin=0, vmax=2, origin="lower", extent=(-11, 11, -2, 22),
                 interpolation="nearest")
    right.scatter(-y, x, s=9, color=ORANGE, lw=0)
    right.plot(0, 0, "^", ms=12, color=BLUE, mec="white", mew=1.5)
    right.annotate("camera", (0, 0), xytext=(0, 12), textcoords="offset points", ha="center")
    right.set(xlabel="right (m)", ylabel="forward (m)")
    right.set_title("The same place in the map")
    # Checked by eye in this frame: forward, left (m), height of the label
    for number, (a, b, z) in enumerate(((10.3, 5.8, 1.1), (11.4, 8.7, 1.8), (13.4, -4.6, 0.9),
                                        (6.7, -3.4, 0.7)), 1):
        style = dict(ha="center", va="center", weight="bold", color="white", fontsize=11,
                     bbox=dict(boxstyle="circle,pad=0.25", fc=BLUE, ec="white", lw=1.5))
        left.text(*project(a, b, z), str(number), **style)
        right.text(-b, a + 1.3, str(number), **style)
    fig.suptitle(f"KITTI 07, frame {frame}: parked cars and house fronts in the map",
                 weight="bold", x=0.01, ha="left")
    save(fig, args.output / "camera_to_map_kitti07.png")


def median_run(truth, runs, offset):
    """The run whose ATE is nearest to the median of all runs."""
    scored = []
    for path in runs:
        t = evaluation.read_tum(path)
        t = PoseTrajectory3D(t.positions_xyz, t.orientations_quat_wxyz, t.timestamps - offset)
        scored.append((evaluation.absolute_error(truth, t)["ate_rmse_m"], path, t))
    if not scored:
        raise SystemExit("error: no saved runs to compare with ground truth")
    middle = np.median([s[0] for s in scored])
    best = min(scored, key=lambda s: abs(s[0] - middle))
    print(f"  {len(scored)} runs, median ATE {middle:.3f} m, drawn: {best[1]} {best[0]:.3f} m")
    return best[0], best[2]


def trajectories(args):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), layout="constrained")
    for ax, sequence in zip(axes, ("00", "05", "07")):
        truth = evaluation.read_kitti_truth(args.kitti / f"poses/{sequence}.txt",
                                            args.kitti / f"sequences/{sequence}/times.txt")
        if sequence == "07":
            files = args.runs.glob("ros/kitti_07_lockfix_*/camera_trajectory.txt")
        else:
            files = args.runs.glob(f"baseline/{sequence}/run_[0-9][0-9]/result/camera_trajectory.txt")
        error, estimate = median_run(truth, sorted(files), KITTI_TIME_OFFSET * (sequence == "07"))
        ref, est = sync.associate_trajectories(truth, estimate, max_diff=0.003)
        est = copy.deepcopy(est)
        est.align(ref, correct_scale=False)
        for t, style in ((truth, dict(color="#b4b4b4", lw=5, label="ground truth")),
                         (est, dict(color=BLUE, lw=1.6, label="ORB-SLAM3 stereo"))):
            ax.plot(t.positions_xyz[:, 0], t.positions_xyz[:, 2], solid_capstyle="round", **style)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="x (m)", ylabel="z (m)")
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"KITTI {sequence}: {truth.path_length / 1000:.1f} km, ATE {error:.2f} m")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False)
    save(fig, args.output / "trajectories_kitti.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--kitti", type=Path, default=Path("datasets/kitti"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for figure in (nav_paths, loop_closure, camera_to_map, trajectories):
            figure(args)
    except FileNotFoundError as error:
        raise SystemExit(f"error: missing input: {error.filename}")


if __name__ == "__main__":
    main()
