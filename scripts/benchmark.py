#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the stereo runner several times per sequence and score every run.

  scripts/benchmark.py --dataset euroc --root datasets/euroc --sequences MH_01_easy \\
      --output runs/baseline

EuRoC sequences are <root>/<sequence>/mav0. KITTI uses the official layout,
<root>/sequences/07 and <root>/poses/07.txt. Finished runs are kept, so the same
command continues an interrupted benchmark. Leave the machine idle meanwhile.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from evo import EvoException

import evaluation

ROOT = Path(__file__).resolve().parent.parent
ORB = ROOT / "third_party/ORB_SLAM3"
SPREAD = ("ate_rmse_m", "scale_check", "rel_translation_percent", "rel_rotation_deg_per_100m",
          "tracked_share", "track_ms_median", "track_ms_p95", "late_frames", "loop_closures", "maps")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upstream_settings(dataset, sequence):
    if dataset == "euroc":
        name = "EuRoC.yaml"
    else:
        number = int(sequence)
        if number <= 2:
            # Upstream's file aborts: ViewpointY is written as an integer. Ours only fixes that.
            return ROOT / "configs/KITTI00-02.yaml"
        name = "KITTI03.yaml" if number == 3 else "KITTI04-12.yaml"
    return ORB / "Examples/Stereo" / name


def sequence_folder(args, sequence):
    return args.root / "sequences" / sequence if args.dataset == "kitti" else args.root / sequence


def read_truth(args, sequence):
    folder = sequence_folder(args, sequence)
    if args.dataset == "euroc":
        return evaluation.read_euroc_truth(folder)
    return evaluation.read_kitti_truth(args.root / "poses" / f"{sequence}.txt",
                                       folder / "times.txt")


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def identity(args, sequence, settings):
    """What must stay the same for runs to be comparable."""
    return {"dataset": args.dataset, "sequence": sequence, "playback": args.playback,
            "settings_sha256": sha256(settings), "runner_sha256": sha256(args.runner),
            "orbslam3_library_sha256": sha256(ORB / "lib/libORB_SLAM3.so")}


def run_once(args, sequence, settings, folder):
    partial = folder.with_name(folder.name + ".partial")
    if partial.exists():  # left by an interrupted benchmark
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        partial.rename(folder.with_name(f"{folder.name}.interrupted-{stamp}"))
    partial.mkdir(parents=True)
    load = os.getloadavg()[0]
    if load > 2:
        print(f"  warning: load average is {load:.1f}, timing may suffer", flush=True)
    command = [args.runner, "--vocabulary", ORB / "Vocabulary/ORBvoc.txt", "--settings", settings,
               "--dataset", args.dataset, "--sequence", sequence_folder(args, sequence),
               "--output", partial / "result", "--playback", args.playback]
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    with open(partial / "runner.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if code in (2, 255):  # 255: upstream's exit(-1) on settings it cannot read
        sys.exit(f"error: the runner rejected its input, see {partial / 'runner.log'}")
    record = {**identity(args, sequence, settings), "exit_code": code, "started": started,
              "load_before": load, "command": [str(c) for c in command],
              "cpu": cpu_name(), "system": platform.platform()}
    (partial / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(folder)


def score(args, truth, folder):
    record = json.loads((folder / "run.json").read_text())
    result = {"run": folder.name, "exit_code": record["exit_code"]}
    if record["exit_code"] != 0:
        return result
    summary = json.loads((folder / "result/summary.json").read_text())
    result.update(
        # share of the whole sequence, so late initialization counts against a run
        tracked_share=summary["frames_in_trajectory"] / summary["frames_processed"],
        maps=len(summary["maps"]),
        **{k: summary[k] for k in ("track_ms_median", "track_ms_p95", "late_frames",
                                   "loop_closures")})
    try:
        estimate = evaluation.read_tum(folder / "result/camera_trajectory.txt")
        result.update(evaluation.absolute_error(truth, estimate))
        if args.dataset == "kitti":
            result.update(evaluation.kitti_relative_error(truth, estimate))
    except (EvoException, ValueError) as error:  # for example too few tracked frames
        result["error"] = str(error)
    return result


def summarize(runs):
    good = [r for r in runs if r["exit_code"] == 0 and "error" not in r]
    out = {"runs": len(runs), "failed_runs": len(runs) - len(good)}
    for key in SPREAD:
        values = [r[key] for r in good if key in r]
        if values:
            out[key] = {"median": float(np.median(values)), "min": min(values), "max": max(values)}
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=("euroc", "kitti"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--sequences", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--settings", type=Path, help="default: the upstream file")
    parser.add_argument("--playback", choices=("realtime", "fast"), default="realtime")
    parser.add_argument("--runner", type=Path, default=ROOT / "build/stereo_runner")
    parser.add_argument("--evaluate-only", action="store_true", help="score saved runs again")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def main():
    args = parse_args()
    # Check every input first: a missing file should not surface an hour later
    truths, settings = {}, {}
    try:
        for sequence in args.sequences:
            settings[sequence] = args.settings or upstream_settings(args.dataset, sequence)
            truths[sequence] = read_truth(args, sequence)
            expected = identity(args, sequence, settings[sequence])
            for path in (args.output / sequence).glob("run_[0-9][0-9]/run.json"):
                saved = json.loads(path.read_text())
                changed = [k for k, v in expected.items() if saved[k] != v]
                if changed and not args.evaluate_only:
                    sys.exit(f"error: {path.parent} was made with a different "
                             f"{', '.join(changed)}. Use a new --output folder.")
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")

    for sequence in args.sequences:
        folder = args.output / sequence
        for number in range(1, args.runs + 1):
            run = folder / f"run_{number:02d}"
            if args.evaluate_only or run.exists():
                continue
            print(f"{sequence}: run {number} of {args.runs}", flush=True)
            run_once(args, sequence, settings[sequence], run)
        runs = [score(args, truths[sequence], p.parent)
                for p in sorted(folder.glob("run_[0-9][0-9]/run.json"))]
        if not runs:
            sys.exit(f"error: no saved runs in {folder}")
        total = summarize(runs)
        (folder / "results.json").write_text(
            json.dumps({"summary": total, "runs": runs}, indent=2) + "\n")
        print(f"{sequence}: {total['runs']} runs, {total['failed_runs']} failed")
        for key in SPREAD:
            if key in total:
                v = total[key]
                print(f"  {key:28s} {v['median']:.4f}  ({v['min']:.4f} to {v['max']:.4f})")


if __name__ == "__main__":
    main()
