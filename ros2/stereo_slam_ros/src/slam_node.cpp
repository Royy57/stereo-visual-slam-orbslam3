// SPDX-License-Identifier: GPL-3.0-or-later
// Runs ORB-SLAM3 on a synchronized stereo pair and publishes its pose, state,
// trajectory and sparse map.

#include <algorithm>
#include <chrono>
#include <filesystem>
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
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <System.h>

#include "frames.hpp"

namespace fs = std::filesystem;
using sensor_msgs::msg::Image;
using Slam = ORB_SLAM3::System;

namespace {

Eigen::Isometry3d ToEigen(const Sophus::SE3f& pose) {
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.linear() = pose.unit_quaternion().cast<double>().normalized().toRotationMatrix();
  result.translation() = pose.translation().cast<double>();
  return result;
}

void WritePose(std::ostream& out, double stamp, const Eigen::Isometry3d& pose) {
  const Eigen::Quaterniond q(pose.linear());
  const auto& t = pose.translation();
  out << stamp << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x() << ' ' << q.y()
      << ' ' << q.z() << ' ' << q.w() << '\n';
}

const char* StateName(int state) {
  switch (state) {
    case ORB_SLAM3::Tracking::OK: return "OK";
    case ORB_SLAM3::Tracking::RECENTLY_LOST: return "RECENTLY_LOST";
    case ORB_SLAM3::Tracking::LOST: return "LOST";
    default: return "NOT_INITIALIZED";
  }
}

std::ofstream OpenOutput(const fs::path& path) {
  std::ofstream file(path);
  if (!file) throw std::runtime_error("cannot write " + path.string());
  file << std::fixed << std::setprecision(9);
  return file;
}

class SlamNode : public rclcpp::Node {
 public:
  SlamNode() : Node("slam") {
    const fs::path vocabulary = declare_parameter<std::string>("vocabulary", "");
    const fs::path settings = declare_parameter<std::string>("settings", "");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
    camera_frame_ = declare_parameter<std::string>("camera_frame", "camera_left_optical");
    map_period_ = declare_parameter<double>("map_period", 1.0);
    output_ = declare_parameter<std::string>("output", "");
    // Camera position in base_link. Its axes are assumed parallel to the base.
    const auto position = declare_parameter<std::vector<double>>("camera_position", {0., 0., 0.});
    if (position.size() != 3) throw std::runtime_error("camera_position needs three values");
    base_camera_.linear() = OpticalToRos();
    base_camera_.translation() << position[0], position[1], position[2];

    for (const fs::path& path : {vocabulary, settings})
      if (!fs::is_regular_file(path)) throw std::runtime_error("cannot read '" + path.string() + "'");
    if (!output_.empty()) {
      if (fs::exists(output_) && !fs::is_empty(output_))
        throw std::runtime_error("output folder is not empty: " + output_.string());
      fs::create_directories(output_);
      frames_ = OpenOutput(output_ / "frames.csv");
      frames_ << "timestamp,state,map_id,track_ms\n";
      live_ = OpenOutput(output_ / "live_trajectory.txt");
      odometry_ = OpenOutput(output_ / "odom_trajectory.txt");
    }

    tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
    auto camera = tf2::eigenToTransform(base_camera_);
    camera.header.stamp = now();
    camera.header.frame_id = base_frame_;
    camera.child_frame_id = camera_frame_;
    static_tf_->sendTransform(camera);

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("odom", 10);
    status_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticStatus>("slam/status", 10);
    const auto latched = rclcpp::QoS(1).transient_local();
    path_pub_ = create_publisher<nav_msgs::msg::Path>("slam/path", latched);
    points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("slam/map_points", latched);

    slam_ = std::make_unique<Slam>(vocabulary.string(), settings.string(), Slam::STEREO, false);

    // Subscribe last: the dataset player starts once it sees both subscriptions
    const auto qos = rclcpp::QoS(kQueue).reliable().get_rmw_qos_profile();
    left_.subscribe(this, "stereo/left/image_raw", qos);
    right_.subscribe(this, "stereo/right/image_raw", qos);
    sync_ = std::make_unique<Sync>(ExactTime(kQueue), left_, right_);
    sync_->registerCallback(&SlamNode::OnStereo, this);
    // Loop closing may go on after the last image. Keep the path up to date then too.
    idle_timer_ = create_wall_timer(std::chrono::seconds(1), [this] {
      if (last_stamp_ && std::chrono::steady_clock::now() - last_image_ > std::chrono::seconds(1))
        PublishPath();
    });
    RCLCPP_INFO(get_logger(), "ready, waiting for stereo images");
  }

  // Lets ORB-SLAM3 finish, then saves the corrected trajectory.
  void Finish() {
    slam_->Shutdown();
    if (output_.empty()) return;
    std::map<unsigned long, std::vector<Slam::PoseRecord>> maps;
    for (const auto& pose : slam_->GetFrameTrajectory())
      if (tracked_.count(pose.timestamp)) maps[pose.mapId].push_back(pose);
    // Separate maps do not share coordinates. Export the one covering most frames.
    const auto main = std::max_element(maps.begin(), maps.end(), [](const auto& a, const auto& b) {
      return a.second.size() < b.second.size();
    });
    std::ofstream camera = OpenOutput(output_ / "camera_trajectory.txt");
    if (main != maps.end())
      for (const auto& pose : main->second) WritePose(camera, pose.timestamp, ToEigen(pose.Twc));
    std::ofstream loops = OpenOutput(output_ / "place_recognitions.csv");
    loops << "type,timestamp,matched_timestamp\n";
    for (const auto& event : slam_->GetPlaceRecognitions())
      loops << (event.isMerge ? "merge," : "loop,") << event.currentTime << ','
            << event.matchedTime << '\n';
    for (std::ofstream* file : {&frames_, &live_, &odometry_, &camera, &loops}) {
      file->close();
      if (!*file) throw std::runtime_error("writing results failed in " + output_.string());
    }
    RCLCPP_INFO(get_logger(), "%zu stereo pairs processed, %zu tracked, results in %s", processed_,
                tracked_.size(), output_.c_str());
  }

 private:
  using ExactTime = message_filters::sync_policies::ExactTime<Image, Image>;
  using Sync = message_filters::Synchronizer<ExactTime>;
  static constexpr int kQueue = 20;
  static constexpr double kTrailStep = 0.5, kTrailTurn = 5 * M_PI / 180;  // between path poses

  void OnStereo(const Image::ConstSharedPtr& left, const Image::ConstSharedPtr& right) {
    const rclcpp::Time stamp(left->header.stamp);
    const double seconds = stamp.seconds();
    const auto start = std::chrono::steady_clock::now();
    slam_->TrackStereo(cv_bridge::toCvShare(left, "mono8")->image,
                       cv_bridge::toCvShare(right, "mono8")->image, seconds);
    const double track_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    ++processed_;
    last_image_ = std::chrono::steady_clock::now();

    const int state = slam_->GetTrackingState();
    std::optional<unsigned long> map_id;
    if (state == ORB_SLAM3::Tracking::OK) map_id = UpdatePose(stamp);
    // Without a tracked pose no transform is sent, so that nobody takes an old
    // pose for a current one. The status says why.
    if (map_id) {
      PublishPose(stamp);
      tracked_.insert(seconds);
    }
    PublishStatus(state, map_id, track_ms);
    if (map_id && (!last_map_time_ || (stamp - *last_map_time_).seconds() >= map_period_)) {
      last_map_time_ = stamp;
      PublishMap(stamp, *map_id);
    }
    if (frames_.is_open()) {
      frames_ << seconds << ',' << StateName(state) << ',';
      if (map_id) frames_ << *map_id;
      frames_ << ',' << track_ms << '\n';
    }
  }

  // Returns the map the camera is in, or nothing if the frame has no usable pose.
  std::optional<unsigned long> UpdatePose(const rclcpp::Time& stamp) {
    const Slam::FrameAnchor anchor = slam_->GetLastFrameAnchor(stamp.seconds());
    if (!anchor.pRefKF) return std::nullopt;
    // Both poses come from the same state of the map. Their difference is the
    // motion alone, also when the map was corrected between the two frames.
    const auto poses = slam_->ResolveAnchors({anchor, last_anchor_});
    const auto &current = poses[0], &previous = poses[1];
    if (!current.valid) return std::nullopt;

    const Eigen::Isometry3d world_base = ToEigen(current.Twc) * base_camera_.inverse();
    motion_.reset();
    // The previous frame loses its map only when that map was cleared
    if (last_stamp_ && !previous.valid) splitter_.Forget(current.mapId);
    if (previous.valid && previous.mapId == current.mapId)
      motion_ = (ToEigen(previous.Twc) * base_camera_.inverse()).inverse() * world_base;
    else if (last_stamp_)
      RCLCPP_WARN(get_logger(), "new or restarted map %lu: motion since the last tracked frame is unknown",
                  current.mapId);
    motion_time_ = last_stamp_ ? (stamp - *last_stamp_).seconds() : 0;

    const Eigen::Isometry3d before = splitter_.MapToOdom();
    splitter_.Update(current.mapId, world_base, motion_);
    // Compare at the robot: far from the origin a small rotation moves it a lot
    const double shift = (splitter_.MapToBase().translation() -
                          before * splitter_.OdomToBase().translation()).norm();
    if (last_stamp_ && shift > 0.5)
      RCLCPP_INFO(get_logger(), "map correction moved the robot by %.2f m", shift);
    last_anchor_ = anchor;
    last_stamp_ = stamp;

    const Eigen::Isometry3d moved = trail_end_.inverse() * splitter_.OdomToBase();
    if (trail_.empty() || moved.translation().norm() >= kTrailStep ||
        Eigen::AngleAxisd(moved.linear()).angle() >= kTrailTurn) {
      trail_.push_back(anchor);
      trail_stamps_.push_back(stamp);
      trail_end_ = splitter_.OdomToBase();
    }
    return current.mapId;
  }

  void PublishPose(const rclcpp::Time& stamp) {
    auto map_to_odom = tf2::eigenToTransform(splitter_.MapToOdom());
    map_to_odom.header.stamp = stamp;
    map_to_odom.header.frame_id = map_frame_;
    map_to_odom.child_frame_id = odom_frame_;
    auto odom_to_base = tf2::eigenToTransform(splitter_.OdomToBase());
    odom_to_base.header.stamp = stamp;
    odom_to_base.header.frame_id = odom_frame_;
    odom_to_base.child_frame_id = base_frame_;
    tf_->sendTransform({map_to_odom, odom_to_base});

    // Covariances stay zero, which means unknown: ORB-SLAM3 does not provide them
    nav_msgs::msg::Odometry odom;
    odom.header = odom_to_base.header;
    odom.child_frame_id = base_frame_;
    odom.pose.pose = tf2::toMsg(splitter_.OdomToBase());
    if (motion_ && motion_time_ > 0) {
      const Eigen::AngleAxisd turn(motion_->linear());
      const Eigen::Vector3d linear = motion_->translation() / motion_time_;
      const Eigen::Vector3d angular = turn.axis() * turn.angle() / motion_time_;
      tf2::toMsg(linear, odom.twist.twist.linear);
      tf2::toMsg(angular, odom.twist.twist.angular);
    }
    odom_pub_->publish(odom);

    if (live_.is_open()) {
      WritePose(live_, stamp.seconds(), splitter_.MapToBase() * base_camera_);
      WritePose(odometry_, stamp.seconds(), splitter_.OdomToBase() * base_camera_);
    }
  }

  void PublishStatus(int state, const std::optional<unsigned long>& map_id, double track_ms) {
    using Status = diagnostic_msgs::msg::DiagnosticStatus;
    Status status;
    status.name = "orb_slam3";
    status.level = map_id ? Status::OK : state == ORB_SLAM3::Tracking::LOST ? Status::ERROR
                                                                            : Status::WARN;
    status.message = StateName(state);
    const auto add = [&status](const std::string& key, const std::string& value) {
      diagnostic_msgs::msg::KeyValue pair;
      pair.key = key;
      pair.value = value;
      status.values.push_back(pair);
    };
    if (map_id) add("map_id", std::to_string(*map_id));
    add("track_ms", std::to_string(track_ms));
    add("processed", std::to_string(processed_));
    status_pub_->publish(status);
  }

  // Driven path in the current state of the map. Every pose hangs on a keyframe, so
  // the whole path follows a loop closure. Stamps are those of the images.
  void PublishPath() {
    if (path_pub_->get_subscription_count() == 0) return;
    std::vector<Slam::FrameAnchor> anchors = trail_;
    anchors.push_back(last_anchor_);
    const auto poses = slam_->ResolveAnchors(anchors);
    const auto& last = poses.back();
    if (!last.valid || !splitter_.Knows(last.mapId)) return;
    nav_msgs::msg::Path path;
    path.header.stamp = *last_stamp_;
    path.header.frame_id = map_frame_;
    const Eigen::Isometry3d map_from_world = splitter_.MapFromWorld(last.mapId);
    for (std::size_t i = 0; i < trail_.size(); ++i) {
      if (!poses[i].valid || poses[i].mapId != last.mapId) continue;
      geometry_msgs::msg::PoseStamped point;
      point.header.frame_id = map_frame_;
      point.header.stamp = trail_stamps_[i];
      point.pose = tf2::toMsg(
          Eigen::Isometry3d(map_from_world * ToEigen(poses[i].Twc) * base_camera_.inverse()));
      path.poses.push_back(point);
    }
    path_pub_->publish(path);
  }

  void PublishMap(const rclcpp::Time& stamp, unsigned long map_id) {
    std_msgs::msg::Header header;
    header.stamp = stamp;
    header.frame_id = map_frame_;
    PublishPath();
    if (points_pub_->get_subscription_count() > 0) {
      const std::vector<Eigen::Vector3f> points = slam_->GetLiveMapPoints();
      const Eigen::Isometry3f map_from_world = splitter_.MapFromWorld(map_id).cast<float>();
      sensor_msgs::msg::PointCloud2 cloud;
      cloud.header = header;
      sensor_msgs::PointCloud2Modifier modifier(cloud);
      modifier.setPointCloud2FieldsByString(1, "xyz");
      modifier.resize(points.size());
      sensor_msgs::PointCloud2Iterator<float> out(cloud, "x");
      for (const Eigen::Vector3f& point : points) {
        const Eigen::Vector3f p = map_from_world * point;
        out[0] = p.x();
        out[1] = p.y();
        out[2] = p.z();
        ++out;
      }
      points_pub_->publish(cloud);
    }
  }

  std::string map_frame_, odom_frame_, base_frame_, camera_frame_;
  double map_period_ = 1;
  fs::path output_;
  Eigen::Isometry3d base_camera_ = Eigen::Isometry3d::Identity();

  std::unique_ptr<Slam> slam_;
  PoseSplitter splitter_;
  Slam::FrameAnchor last_anchor_;
  std::optional<rclcpp::Time> last_stamp_, last_map_time_;
  std::optional<Eigen::Isometry3d> motion_;
  double motion_time_ = 0;
  std::vector<Slam::FrameAnchor> trail_;
  std::vector<rclcpp::Time> trail_stamps_;
  Eigen::Isometry3d trail_end_ = Eigen::Isometry3d::Identity();
  std::chrono::steady_clock::time_point last_image_;
  rclcpp::TimerBase::SharedPtr idle_timer_;
  std::set<double> tracked_;
  std::size_t processed_ = 0;
  std::ofstream frames_, live_, odometry_;

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr status_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub_;
  message_filters::Subscriber<Image> left_, right_;
  std::unique_ptr<Sync> sync_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    const auto node = std::make_shared<SlamNode>();
    rclcpp::spin(node);
    node->Finish();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << std::endl;
    code = 2;
  }
  rclcpp::shutdown();
  if (code) std::_Exit(code);  // ORB-SLAM3 threads may still be running
  return 0;
}
