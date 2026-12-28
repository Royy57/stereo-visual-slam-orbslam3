// SPDX-License-Identifier: GPL-3.0-or-later
// Builds an occupancy grid from a KITTI sequence and a trajectory, without ROS.
// With ground-truth poses it shows the mapping error alone, with SLAM poses the
// localization error is added.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "dataset.hpp"
#include "occupancy.hpp"

namespace fs = std::filesystem;

namespace {

constexpr char kUsage[] =
    "Usage: build_grid --sequence DIR --trajectory FILE --output DIR [options]\n"
    "  --sequence     KITTI sequence folder, for example datasets/kitti/sequences/07\n"
    "  --trajectory   left camera poses: a KITTI poses file, or camera_trajectory.txt of a run\n"
    "  --time-offset  added to the timestamps in the trajectory (-1000 for runs through ROS)\n"
    "  --no-footprint do not mark the place of the vehicle itself as free\n"
    "The output folder must be new or empty. Writes map.pgm and map.yaml for Nav2, and\n"
    "poses.csv and summary.json.\n";

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

struct Options {
  fs::path sequence, trajectory, output;
  double time_offset = 0;
  bool footprint = true;
};

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << kUsage;
      std::exit(0);
    }
    if (arg == "--no-footprint") {
      options.footprint = false;
      continue;
    }
    if (arg != "--sequence" && arg != "--trajectory" && arg != "--output" && arg != "--time-offset")
      Fail("unknown option " + arg + "\n" + kUsage);
    if (++i == argc) Fail(arg + " needs a value");
    const std::string value = argv[i];
    if (arg == "--sequence") options.sequence = value;
    if (arg == "--trajectory") options.trajectory = value;
    if (arg == "--output") options.output = value;
    if (arg == "--time-offset") {
      std::istringstream in(value);
      if (!(in >> options.time_offset) || !in.eof()) Fail("--time-offset must be a number");
    }
  }
  if (options.sequence.empty() || options.trajectory.empty() || options.output.empty())
    Fail(std::string("missing required option\n") + kUsage);
  return options;
}

StereoCamera ReadCamera(const fs::path& path) {
  std::ifstream file(path);
  double left[12] = {}, right[12] = {};
  int found = 0;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream words(line);
    std::string name;
    words >> name;
    if (name != "P0:" && name != "P1:") continue;
    for (double& value : name == "P0:" ? left : right) words >> value;
    if (!words) Fail("bad line in " + path.string());
    ++found;
  }
  if (found != 2 || !(left[0] > 0) || !(right[3] < 0)) Fail("no usable P0 and P1 in " + path.string());
  return {left[0], left[5], left[2], left[6], -right[3] / right[0]};
}

// Camera axes are z forward, x right. The map has x forward and y left of the first camera.
Pose2 OnMap(double x, double z, double forward_x, double forward_z) {
  return {z, -x, std::atan2(-forward_x, forward_z)};
}

struct FramePose {
  std::size_t frame;
  Pose2 pose;
};

std::vector<FramePose> ReadTrajectory(const Options& options, const StereoSequence& sequence) {
  std::ifstream file(options.trajectory);
  if (!file) Fail("cannot read " + options.trajectory.string());
  std::vector<FramePose> poses;
  std::string line;
  std::size_t number = 0;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream words(line);
    std::vector<double> v;
    for (double value; words >> value;) v.push_back(value);
    if (!words.eof()) Fail("bad line in " + options.trajectory.string() + ": " + line);
    if (v.size() == 12) {  // KITTI: one 3x4 matrix per frame
      poses.push_back({number, OnMap(v[3], v[11], v[2], v[10])});
    } else if (v.size() == 8) {  // TUM: time, position, quaternion x y z w
      const double time = v[0] + options.time_offset;
      const auto& frames = sequence.frames;
      const auto next = std::lower_bound(
          frames.begin(), frames.end(), time - 0.003,
          [](const StereoFrame& frame, double t) { return frame.timestamp < t; });
      if (next == frames.end() || std::abs(next->timestamp - time) > 0.003)
        Fail("no image at time " + std::to_string(time) + ", check --time-offset");
      const double qx = v[4], qy = v[5], qz = v[6], qw = v[7];
      poses.push_back({static_cast<std::size_t>(next - frames.begin()),
                       OnMap(v[1], v[3], 2 * (qx * qz + qw * qy), 1 - 2 * (qx * qx + qy * qy))});
    } else {
      Fail("expected 8 or 12 numbers per line in " + options.trajectory.string());
    }
    ++number;
  }
  if (poses.empty()) Fail("no poses in " + options.trajectory.string());
  if (poses.back().frame >= sequence.frames.size()) Fail("more poses than images");
  return poses;
}

cv::Mat ReadImage(const fs::path& path) {
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (image.empty()) Fail("cannot decode image: " + path.string());
  return image;
}

std::ofstream OpenOutput(const fs::path& path) {
  std::ofstream file(path);
  if (!file) Fail("cannot write " + path.string());
  return file;
}

void Close(std::ofstream& file) {
  file.close();
  if (!file) Fail("writing the results failed");
}

void Run(const Options& options) {
  const StereoSequence sequence = LoadSequence(DatasetType::kKitti, options.sequence);
  const StereoCamera camera = ReadCamera(options.sequence / "calib.txt");
  const std::vector<FramePose> trajectory = ReadTrajectory(options, sequence);
  if (fs::exists(options.output) && !fs::is_empty(options.output))
    Fail("output folder is not empty: " + options.output.string());
  fs::create_directories(options.output);

  // A standing vehicle would otherwise count the same view many times
  constexpr double kMinTravel = 0.5, kMinTurn = 5 * CV_PI / 180;
  MapperParams params;
  if (!options.footprint) params.vehicle_half_width = 0;
  std::vector<Scan> scans;
  std::vector<Pose2> poses;
  std::ofstream used = OpenOutput(options.output / "poses.csv");
  used << std::fixed << std::setprecision(4)
       << "frame,x,y,yaw,ground_found,ground_height,ground_slope_x,ground_slope_y\n";
  std::vector<double> times;
  std::size_t no_ground = 0;
  for (const FramePose& item : trajectory) {
    const Pose2& pose = item.pose;
    if (!poses.empty() &&
        std::hypot(pose.x - poses.back().x, pose.y - poses.back().y) < kMinTravel &&
        std::abs(std::remainder(pose.yaw - poses.back().yaw, 2 * CV_PI)) < kMinTurn)
      continue;
    const StereoFrame& frame = sequence.frames[item.frame];
    const cv::Mat left = ReadImage(frame.left), right = ReadImage(frame.right);
    const auto start = std::chrono::steady_clock::now();
    scans.push_back(MakeScan(ComputeDisparity(left, right), camera, params));
    times.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count());
    poses.push_back(pose);
    const Scan& scan = scans.back();
    no_ground += !scan.ground_found;
    used << item.frame << ',' << pose.x << ',' << pose.y << ',' << pose.yaw << ','
         << scan.ground_found << ',' << scan.ground[0] << ',' << scan.ground[1] << ','
         << scan.ground[2] << '\n';
    if (scans.size() % 100 == 0) std::cout << scans.size() << " scans" << std::endl;
  }
  Close(used);

  const auto start = std::chrono::steady_clock::now();
  const Grid grid = BuildGrid(scans, poses, params);
  const double build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  SaveMap(grid, options.output);
  std::sort(times.begin(), times.end());

  std::ofstream summary = OpenOutput(options.output / "summary.json");
  summary << "{\n  \"sequence\": " << options.sequence << ",\n  \"trajectory\": "
          << options.trajectory << ",\n  \"poses_in_trajectory\": " << trajectory.size()
          << ",\n  \"scans\": " << scans.size() << ",\n  \"scans_without_ground\": " << no_ground
          << ",\n  \"scan_ms_median\": " << times[times.size() / 2]
          << ",\n  \"scan_ms_max\": " << times.back() << ",\n  \"build_grid_ms\": " << build_ms
          << ",\n  \"width\": " << grid.width << ",\n  \"height\": " << grid.height
          << ",\n  \"settings\": {\"camera_height\": " << params.camera_height
          << ", \"resolution\": " << params.resolution << ", \"max_range\": " << params.max_range
          << ", \"half_view_deg\": " << params.half_view_deg
          << ", \"bearing_step_deg\": " << params.bearing_step_deg
          << ", \"ground_tolerance\": " << params.ground_tolerance
          << ", \"min_obstacle_height\": " << params.min_obstacle_height
          << ", \"max_obstacle_height\": " << params.max_obstacle_height
          << ", \"min_obstacle_points\": " << params.min_obstacle_points
          << ", \"max_ground_start\": " << params.max_ground_start
          << ", \"near_free\": " << params.near_free
          << ", \"max_ground_gap\": " << params.max_ground_gap
          << ", \"vehicle_half_width\": " << params.vehicle_half_width << ", \"hit\": " << params.hit
          << ", \"miss\": " << params.miss << ", \"min_log_odds\": " << params.min_log_odds
          << ", \"max_log_odds\": " << params.max_log_odds
          << ", \"occupied_above\": " << params.occupied_above
          << ", \"free_below\": " << params.free_below << ", \"min_travel\": " << kMinTravel
          << "}\n}\n";
  Close(summary);
  std::cout << scans.size() << " scans, " << no_ground << " without a ground plane, median "
            << times[times.size() / 2] << " ms per scan, grid " << grid.width << " x "
            << grid.height << " built in " << build_ms << " ms: " << options.output.string()
            << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Run(ParseOptions(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << std::endl;
    return 2;
  }
  return 0;
}
