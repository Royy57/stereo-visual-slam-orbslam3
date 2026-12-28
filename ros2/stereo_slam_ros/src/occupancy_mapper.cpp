// SPDX-License-Identifier: GPL-3.0-or-later
// Builds the occupancy grid for Nav2 from rectified stereo images and the driven path
// published by slam_node. The path holds corrected poses, and the grid is always built
// from all scans at their latest poses, so a loop closure moves the whole map.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/synchronizer.h>

#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "occupancy.hpp"

namespace fs = std::filesystem;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

namespace {

class OccupancyMapper : public rclcpp::Node {
 public:
  OccupancyMapper() : Node("occupancy_mapper") {
    params_.camera_height = declare_parameter<double>("camera_height", params_.camera_height);
    params_.resolution = declare_parameter<double>("resolution", params_.resolution);
    params_.max_range = declare_parameter<double>("max_range", params_.max_range);
    output_ = declare_parameter<std::string>("output", "");
    if (!output_.empty()) {
      if (fs::exists(output_) && !fs::is_empty(output_))
        throw std::runtime_error("output folder is not empty: " + output_.string());
      fs::create_directories(output_);
    }

    const auto latched = rclcpp::QoS(1).transient_local();
    map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("map", latched);
    left_info_ = create_subscription<CameraInfo>(
        "stereo/left/camera_info", 5, [this](const CameraInfo& info) { left_camera_ = info; });
    right_info_ = create_subscription<CameraInfo>(
        "stereo/right/camera_info", 5, [this](const CameraInfo& info) { OnRightInfo(info); });
    path_ = create_subscription<nav_msgs::msg::Path>(
        "slam/path", latched, [this](const nav_msgs::msg::Path& path) { OnPath(path); });
    const auto qos = rclcpp::QoS(20).reliable().get_rmw_qos_profile();
    left_.subscribe(this, "stereo/left/image_raw", qos);
    right_.subscribe(this, "stereo/right/image_raw", qos);
    sync_ = std::make_unique<Sync>(ExactTime(20), left_, right_);
    sync_->registerCallback(&OccupancyMapper::OnStereo, this);

    // One scan per call, so that images keep coming in between
    scan_timer_ = create_wall_timer(std::chrono::milliseconds(5), [this] { MakeNextScan(); });
    map_timer_ = create_wall_timer(std::chrono::seconds(1), [this] { UpdateMap(); });
  }

  void Finish() {
    UpdateMap();
    if (missing_ > 0)
      RCLCPP_WARN(get_logger(), "%zu poses came too late, their images were gone", missing_);
    if (output_.empty() || grid_.cells.empty()) return;
    SaveMap(grid_, output_);
    std::ofstream file(output_ / "poses.csv");
    file << std::fixed << std::setprecision(4)
         << "stamp,x,y,yaw,ground_found,ground_height,ground_slope_x,ground_slope_y\n";
    for (const auto& [stamp, pose] : used_) {
      const Scan& scan = scans_.at(stamp);
      file << stamp / 1e9 << ',' << pose.x << ',' << pose.y << ',' << pose.yaw << ','
           << scan.ground_found << ',' << scan.ground[0] << ',' << scan.ground[1] << ','
           << scan.ground[2] << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("writing results failed in " + output_.string());
    RCLCPP_INFO(get_logger(), "%zu scans, slowest %.0f ms, slowest grid %.0f ms, results in %s",
                used_.size(), slowest_scan_, slowest_grid_, output_.c_str());
  }

 private:
  using ExactTime = message_filters::sync_policies::ExactTime<Image, Image>;
  using Sync = message_filters::Synchronizer<ExactTime>;
  using Stamp = int64_t;  // nanoseconds
  static constexpr std::size_t kImages = 60;  // stereo pairs waiting for their pose
  static constexpr double kCorrection = 1;    // metres. Larger shifts are logged and saved

  static Stamp ToStamp(const builtin_interfaces::msg::Time& time) {
    return rclcpp::Time(time).nanoseconds();
  }

  void OnRightInfo(const CameraInfo& right) {
    if (camera_ || !left_camera_) return;
    const auto rectified = [](const CameraInfo& info) {
      return std::all_of(info.d.begin(), info.d.end(), [](double d) { return d == 0; }) &&
             info.k[0] == info.p[0] && info.k[2] == info.p[2];
    };
    if (!rectified(*left_camera_) || !rectified(right))
      throw std::runtime_error("the occupancy mapper needs rectified images, such as KITTI");
    const auto& p = left_camera_->p;
    camera_ = StereoCamera{p[0], p[5], p[2], p[6], -right.p[3] / right.p[0]};
    if (!(camera_->baseline > 0)) throw std::runtime_error("no baseline in the right camera info");
  }

  void OnStereo(const Image::ConstSharedPtr& left, const Image::ConstSharedPtr& right) {
    images_.push_back({ToStamp(left->header.stamp), left, right});
    if (images_.size() > kImages) images_.pop_front();
  }

  void OnPath(const nav_msgs::msg::Path& path) {
    header_ = path.header;
    poses_.clear();
    double shift = 0;
    for (const auto& item : path.poses) {
      const auto& t = item.pose.position;
      const auto& q = item.pose.orientation;
      const Pose2 pose{t.x, t.y, std::atan2(2 * (q.w * q.z + q.x * q.y),
                                            1 - 2 * (q.y * q.y + q.z * q.z))};
      const Stamp stamp = ToStamp(item.header.stamp);
      poses_[stamp] = pose;
      if (!scans_.count(stamp) && !skipped_.count(stamp)) pending_.insert(stamp);
      const auto old = used_.find(stamp);
      if (old != used_.end())
        shift = std::max(shift, std::hypot(pose.x - old->second.x, pose.y - old->second.y));
    }
    if (shift < kCorrection) return;
    ++corrections_;
    RCLCPP_INFO(get_logger(), "correction %d moved the path by up to %.2f m, rebuilding the grid",
                corrections_, shift);
    if (output_.empty()) return;
    const fs::path folder = output_ / ("before_correction_" + std::to_string(corrections_));
    fs::create_directories(folder);
    SaveMap(grid_, folder);
  }

  void MakeNextScan() {
    if (!camera_ || pending_.empty()) return;
    const Stamp stamp = *pending_.begin();
    const auto image = std::find_if(images_.begin(), images_.end(),
                                    [stamp](const Pair& pair) { return pair.stamp == stamp; });
    if (image == images_.end()) {
      // The path can overtake the images on their way here
      if (images_.empty() || images_.back().stamp < stamp) return;
      pending_.erase(stamp);
      skipped_.insert(stamp);
      ++missing_;
      return;
    }
    pending_.erase(stamp);
    const auto start = std::chrono::steady_clock::now();
    scans_[stamp] = MakeScan(ComputeDisparity(cv_bridge::toCvShare(image->left, "mono8")->image,
                                              cv_bridge::toCvShare(image->right, "mono8")->image),
                             *camera_, params_);
    slowest_scan_ = std::max(slowest_scan_, Milliseconds(start));
  }

  void UpdateMap() {
    std::map<Stamp, Pose2> use;
    for (const auto& [stamp, pose] : poses_)
      if (scans_.count(stamp)) use[stamp] = pose;
    // Nothing to do while the vehicle stands and no pose has moved noticeably
    const auto same = [](const auto& a, const auto& b) {
      return a.first == b.first &&
             std::hypot(a.second.x - b.second.x, a.second.y - b.second.y) < 0.02 &&
             std::abs(std::remainder(a.second.yaw - b.second.yaw, 2 * M_PI)) < 0.002;
    };
    if (use.empty() ||
        (use.size() == used_.size() && std::equal(use.begin(), use.end(), used_.begin(), same)))
      return;
    const auto start = std::chrono::steady_clock::now();
    std::vector<Scan> scans;
    std::vector<Pose2> poses;
    for (const auto& [stamp, pose] : use) {
      scans.push_back(scans_.at(stamp));
      poses.push_back(pose);
    }
    grid_ = BuildGrid(scans, poses, params_);
    used_ = std::move(use);

    nav_msgs::msg::OccupancyGrid message;
    message.header = header_;
    message.info.map_load_time = header_.stamp;
    message.info.resolution = static_cast<float>(grid_.resolution);
    message.info.width = grid_.width;
    message.info.height = grid_.height;
    message.info.origin.position.x = grid_.origin_x;
    message.info.origin.position.y = grid_.origin_y;
    message.info.origin.orientation.w = 1;
    message.data = grid_.cells;
    map_pub_->publish(message);
    slowest_grid_ = std::max(slowest_grid_, Milliseconds(start));
  }

  static double Milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
  }

  struct Pair {
    Stamp stamp;
    Image::ConstSharedPtr left, right;
  };

  MapperParams params_;
  fs::path output_;
  std::optional<CameraInfo> left_camera_;
  std::optional<StereoCamera> camera_;
  std::deque<Pair> images_;
  std_msgs::msg::Header header_;
  std::map<Stamp, Pose2> poses_;  // latest path
  std::map<Stamp, Pose2> used_;   // poses in grid_
  std::map<Stamp, Scan> scans_;
  std::set<Stamp> pending_, skipped_;
  Grid grid_;
  std::size_t missing_ = 0;
  int corrections_ = 0;
  double slowest_scan_ = 0, slowest_grid_ = 0;

  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr left_info_, right_info_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_;
  message_filters::Subscriber<Image> left_, right_;
  std::unique_ptr<Sync> sync_;
  rclcpp::TimerBase::SharedPtr scan_timer_, map_timer_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    const auto node = std::make_shared<OccupancyMapper>();
    rclcpp::spin(node);
    node->Finish();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << std::endl;
    code = 2;
  }
  rclcpp::shutdown();
  return code;
}
