// SPDX-License-Identifier: GPL-3.0-or-later
#include "occupancy.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

namespace {

constexpr double kDegree = CV_PI / 180;

double PlaneHeight(const cv::Vec3d& plane, double x, double y) {
  return plane[0] + plane[1] * x + plane[2] * y;
}

// A road deviates little from the plane the vehicle stands on
bool Plausible(const cv::Vec3d& plane) {
  return std::abs(plane[0]) < 0.3 && std::abs(plane[1]) < 0.08 && std::abs(plane[2]) < 0.08;
}

// Road plane from points near the expected road height: RANSAC, then least squares.
bool FitGround(const std::vector<cv::Point3f>& points, cv::Vec3d& plane) {
  constexpr double kInlier = 0.05;
  constexpr std::size_t kMinPoints = 200;
  if (points.size() < kMinPoints) return false;
  cv::RNG random(1);  // fixed seed, so that a scan is reproducible
  std::size_t best = 0;
  const int count = static_cast<int>(points.size());
  for (int trial = 0; trial < 100; ++trial) {
    cv::Matx33d a;
    cv::Vec3d z;
    for (int i = 0; i < 3; ++i) {
      const cv::Point3f& p = points[random.uniform(0, count)];
      a(i, 0) = 1;
      a(i, 1) = p.x;
      a(i, 2) = p.y;
      z[i] = p.z;
    }
    if (std::abs(cv::determinant(a)) < 1) continue;  // nearly on one line
    const cv::Vec3d candidate = a.solve(z, cv::DECOMP_LU);
    if (!Plausible(candidate)) continue;
    const std::size_t inliers = std::count_if(points.begin(), points.end(), [&](const auto& p) {
      return std::abs(p.z - PlaneHeight(candidate, p.x, p.y)) < kInlier;
    });
    if (inliers > best) {
      best = inliers;
      plane = candidate;
    }
  }
  if (best < kMinPoints || best * 10 < points.size() * 3) return false;

  cv::Matx33d ata = cv::Matx33d::zeros();
  cv::Vec3d atz(0, 0, 0);
  for (const cv::Point3f& p : points) {
    if (std::abs(p.z - PlaneHeight(plane, p.x, p.y)) >= kInlier) continue;
    const cv::Vec3d row(1, p.x, p.y);
    ata += row * row.t();
    atz += row * static_cast<double>(p.z);
  }
  const cv::Vec3d refined = ata.solve(atz, cv::DECOMP_CHOLESKY);
  if (Plausible(refined)) plane = refined;
  return true;
}

}  // namespace

cv::Mat ComputeDisparity(const cv::Mat& left, const cv::Mat& right) {
  if (left.type() != CV_8UC1 || right.type() != CV_8UC1 || left.size() != right.size())
    throw std::runtime_error("stereo matching needs two 8-bit grayscale images of the same size");
  constexpr int kBlock = 5;
  const auto matcher = cv::StereoSGBM::create(
      0, 128, kBlock, 8 * kBlock * kBlock, 32 * kBlock * kBlock, 1, 31, 10, 100, 2,
      cv::StereoSGBM::MODE_SGBM_3WAY);
  cv::Mat fixed, disparity;
  matcher->compute(left, right, fixed);
  fixed.convertTo(disparity, CV_32F, 1.0 / cv::StereoMatcher::DISP_SCALE);
  return disparity;
}

Scan MakeScan(const cv::Mat& disparity, const StereoCamera& camera, const MapperParams& params) {
  CV_Assert(disparity.type() == CV_32F);
  // Vehicle frame: x forward, y left, z up from the nominal road height
  std::vector<cv::Point3f> points, road;
  points.reserve(disparity.total());
  for (int v = 0; v < disparity.rows; ++v) {
    const float* row = disparity.ptr<float>(v);
    for (int u = 0; u < disparity.cols; ++u) {
      if (!(row[u] > 0)) continue;
      const double x = camera.fx * camera.baseline / row[u];
      if (x > params.max_range) continue;
      const cv::Point3f p(x, (camera.cx - u) * x / camera.fx,
                          params.camera_height + (camera.cy - v) * x / camera.fy);
      points.push_back(p);
      if (u % 4 == 0 && v % 2 == 0 && p.x < 15 && std::abs(p.y) < 5 &&
          std::abs(p.z) < 0.3 + 0.03 * p.x)
        road.push_back(p);
    }
  }

  Scan scan;
  cv::Vec3d plane(0, 0, 0);
  scan.ground_found = FitGround(road, plane);
  if (scan.ground_found) scan.ground = plane;

  const int bearings =
      static_cast<int>(std::lround(2 * params.half_view_deg / params.bearing_step_deg));
  const int ranges = static_cast<int>(std::ceil(params.max_range / params.resolution));
  cv::Mat obstacles = cv::Mat::zeros(bearings, ranges, CV_32S);
  cv::Mat ground = cv::Mat::zeros(bearings, ranges, CV_8U);
  for (const cv::Point3f& p : points) {
    const int bearing = cvFloor((std::atan2(p.y, p.x) / kDegree + params.half_view_deg) /
                                params.bearing_step_deg);
    const int range = cvFloor(std::hypot(p.x, p.y) / params.resolution);
    if (bearing < 0 || bearing >= bearings || range >= ranges) continue;
    const double height = p.z - PlaneHeight(scan.ground, p.x, p.y);
    if (std::abs(height) < params.ground_tolerance)
      ground.at<uchar>(bearing, range) = 1;
    else if (height > params.min_obstacle_height && height < params.max_obstacle_height)
      ++obstacles.at<int>(bearing, range);
  }

  scan.rays.resize(bearings);
  for (int b = 0; b < bearings; ++b) {
    Scan::Ray& ray = scan.rays[b];
    int end = ranges;  // first range cell that cannot be free
    for (int r = 0; r < ranges; ++r) {
      if (obstacles.at<int>(b, r) < params.min_obstacle_points) continue;
      ray.hit = static_cast<float>((r + 0.5) * params.resolution);
      end = r;
      break;
    }
    const double forward =
        std::cos(((b + 0.5) * params.bearing_step_deg - params.half_view_deg) * kDegree);
    int first = -1, last = -1;
    for (int r = 0; r < end; ++r) {
      if (!ground.at<uchar>(b, r)) continue;
      if (first < 0) {
        if (r * params.resolution * forward > params.max_ground_start) break;
        first = r;
      } else if ((r - last) * params.resolution > params.max_ground_gap) {
        break;
      }
      last = r;
    }
    if (first >= 0) {
      ray.free_from = static_cast<float>(first * params.resolution);
      ray.free_to = static_cast<float>((last + 1) * params.resolution);
    }
    const double near = params.near_free / forward;
    const double seen = first >= 0 ? ray.free_from : end < ranges ? end * params.resolution : 0;
    if (seen > near) {
      ray.free_from = static_cast<float>(near);
      if (first < 0) ray.free_to = static_cast<float>(std::min(seen, params.max_ground_start / forward));
    }
  }
  return scan;
}

Grid BuildGrid(const std::vector<Scan>& scans, const std::vector<Pose2>& poses,
               const MapperParams& params) {
  if (scans.size() != poses.size()) throw std::runtime_error("every scan needs one pose");
  Grid grid;
  grid.resolution = params.resolution;
  if (scans.empty()) return grid;

  double min_x = poses[0].x, max_x = min_x, min_y = poses[0].y, max_y = min_y;
  for (const Pose2& pose : poses) {
    min_x = std::min(min_x, pose.x);
    max_x = std::max(max_x, pose.x);
    min_y = std::min(min_y, pose.y);
    max_y = std::max(max_y, pose.y);
  }
  // Whole cells, so that the raster does not shift when the grid grows
  const double margin = params.max_range + 2 * params.resolution;
  const auto cell = [&](double value) { return cvFloor(value / params.resolution); };
  const int first_x = cell(min_x - margin), first_y = cell(min_y - margin);
  grid.width = cell(max_x + margin) - first_x + 1;
  grid.height = cell(max_y + margin) - first_y + 1;
  grid.origin_x = first_x * params.resolution;
  grid.origin_y = first_y * params.resolution;

  const std::size_t size = static_cast<std::size_t>(grid.width) * grid.height;
  std::vector<float> log_odds(size, 0);
  std::vector<int> seen(size, -1);  // last scan that changed the cell: one vote per scan
  for (std::size_t s = 0; s < scans.size(); ++s) {
    const Pose2& pose = poses[s];
    const int id = static_cast<int>(s);
    const auto vote = [&](double bearing, double range, double change) {
      const int x = cell(pose.x + range * std::cos(pose.yaw + bearing)) - first_x;
      const int y = cell(pose.y + range * std::sin(pose.yaw + bearing)) - first_y;
      const std::size_t i = static_cast<std::size_t>(y) * grid.width + x;
      if (seen[i] == id) return;
      seen[i] = id;
      log_odds[i] = std::clamp(log_odds[i] + change, params.min_log_odds, params.max_log_odds);
    };
    const auto bearing = [&](std::size_t i) {
      return ((i + 0.5) * params.bearing_step_deg - params.half_view_deg) * kDegree;
    };
    if (params.vehicle_half_width > 0) {
      const double radius = params.vehicle_half_width + params.resolution / 2;
      for (int y = cell(pose.y - radius); y <= cell(pose.y + radius); ++y)
        for (int x = cell(pose.x - radius); x <= cell(pose.x + radius); ++x)
          if (std::hypot((x + 0.5) * params.resolution - pose.x,
                         (y + 0.5) * params.resolution - pose.y) <= radius)
            log_odds[static_cast<std::size_t>(y - first_y) * grid.width + (x - first_x)] =
                static_cast<float>(params.min_log_odds);
    }
    // Obstacles first: a neighbouring ray must not clear a cell this scan saw occupied
    const auto& rays = scans[s].rays;
    for (std::size_t i = 0; i < rays.size(); ++i)
      if (rays[i].hit > 0) vote(bearing(i), rays[i].hit, params.hit);
    const double step = params.resolution / 2;
    for (std::size_t i = 0; i < rays.size(); ++i)
      for (double r = rays[i].free_from + step / 2; r < rays[i].free_to; r += step)
        vote(bearing(i), r, params.miss);
  }

  grid.cells.resize(size);
  std::transform(log_odds.begin(), log_odds.end(), grid.cells.begin(), [&](float value) {
    return static_cast<std::int8_t>(value > params.occupied_above ? 100
                                    : value < params.free_below   ? 0
                                                                  : -1);
  });
  return grid;
}

void SaveMap(const Grid& grid, const std::filesystem::path& folder) {
  cv::Mat image(grid.height, grid.width, CV_8U);
  for (int y = 0; y < grid.height; ++y)
    for (int x = 0; x < grid.width; ++x) {
      const int value = grid.cells[static_cast<std::size_t>(y) * grid.width + x];
      // The image starts at the top, the grid at the lowest y
      image.at<uchar>(grid.height - 1 - y, x) = value < 0 ? 205 : value == 0 ? 254 : 0;
    }
  std::ofstream yaml(folder / "map.yaml");
  yaml << "image: map.pgm\nmode: trinary\nresolution: " << grid.resolution << "\norigin: ["
       << grid.origin_x << ", " << grid.origin_y
       << ", 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n";
  yaml.close();
  if (!yaml || !cv::imwrite((folder / "map.pgm").string(), image))
    throw std::runtime_error("cannot write the map to " + folder.string());
}
