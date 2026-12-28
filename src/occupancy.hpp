// SPDX-License-Identifier: GPL-3.0-or-later
// 2D occupancy grid from rectified stereo images of a ground vehicle.
//
// Every stereo pair becomes a scan in the vehicle frame: per bearing, how far the
// ground was seen free and where the nearest obstacle is. A grid is the sum of the
// scans at their poses, so it can be rebuilt whenever SLAM corrects those poses.
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>

struct StereoCamera {
  double fx, fy, cx, cy;
  double baseline;  // metres
};

struct MapperParams {
  double camera_height = 1.65;  // metres above the road
  double resolution = 0.2;      // cell size, metres
  double max_range = 20;        // depth errors grow with the square of the range
  double half_view_deg = 45;    // scans cover this angle to both sides
  double bearing_step_deg = 0.25;
  double ground_tolerance = 0.15;  // height above the ground plane still taken as ground
  double min_obstacle_height = 0.3, max_obstacle_height = 2.0;
  int min_obstacle_points = 5;   // per bearing and range cell
  double max_ground_start = 8;   // forward distance. The camera sees the road from about 6 m on
  // Between this forward distance and the visible road, a ray without an obstacle counts as
  // free too. Only things lower than about 0.6 m can hide there, below the image. Without
  // it, the trail of a car driving ahead is never cleared.
  double near_free = 4;
  double max_ground_gap = 1.5;   // free space ends at a larger hole in the ground
  // Where the vehicle stood, the ground was free. This clears what is left of a car that
  // drove ahead. Zero turns it off, to check the scans against the driven path.
  double vehicle_half_width = 0.9;
  // Log-odds per scan and cell
  double hit = 0.85, miss = -0.4, min_log_odds = -2, max_log_odds = 3.5;
  double occupied_above = 0.4, free_below = -0.3;
};

struct Scan {
  struct Ray {
    float hit = 0;                    // range of the nearest obstacle, 0 if there is none
    float free_from = 0, free_to = 0;  // equal if no ground was seen
  };
  std::vector<Ray> rays;  // from right to left, counter-clockwise like ROS angles
  // Ground height = ground[0] + ground[1] * x + ground[2] * y, in the vehicle frame
  cv::Vec3d ground;
  bool ground_found = false;  // otherwise a flat road at the nominal height is assumed
};

struct Pose2 {
  double x = 0, y = 0, yaw = 0;
};

// Laid out like nav_msgs/OccupancyGrid: row by row from the lowest y
struct Grid {
  double resolution = 0, origin_x = 0, origin_y = 0;
  int width = 0, height = 0;
  std::vector<std::int8_t> cells;  // -1 unknown, 0 free, 100 occupied
};

// Disparity of the left image in pixels (CV_32F), not positive where unknown
cv::Mat ComputeDisparity(const cv::Mat& left, const cv::Mat& right);

Scan MakeScan(const cv::Mat& disparity, const StereoCamera& camera, const MapperParams& params);

// Takes one pose per scan
Grid BuildGrid(const std::vector<Scan>& scans, const std::vector<Pose2>& poses,
               const MapperParams& params);

// Writes map.pgm and map.yaml as nav2_map_server reads them
void SaveMap(const Grid& grid, const std::filesystem::path& folder);
