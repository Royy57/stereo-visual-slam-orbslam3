// SPDX-License-Identifier: GPL-3.0-or-later
// Conversion from ORB-SLAM3 camera poses to the REP 105 frames
// map -> odom -> base_link.
#pragma once

#include <map>
#include <optional>

#include <Eigen/Geometry>

// Rotation from the camera optical frame (z forward, x right, y down) to a frame
// with ROS axes (x forward, y left, z up).
inline Eigen::Matrix3d OpticalToRos() {
  Eigen::Matrix3d rotation;
  rotation << 0, 0, 1,
             -1, 0, 0,
              0, -1, 0;
  return rotation;
}

// Splits the SLAM pose in two. odom -> base_link only accumulates frame-to-frame
// motion, so it is continuous. map -> odom takes up every correction of the map.
class PoseSplitter {
 public:
  // map_id:     SLAM map the pose belongs to. Maps do not share coordinates.
  // world_base: base pose in that map.
  // motion:     base motion since the previous update, if it is known.
  void Update(unsigned long map_id, const Eigen::Isometry3d& world_base,
              const std::optional<Eigen::Isometry3d>& motion) {
    if (motion) odom_base_ = Orthonormal(odom_base_ * *motion);
    auto it = map_from_world_.find(map_id);
    if (it == map_from_world_.end()) {
      // The first map starts at the identity. A later one starts where the robot
      // was last seen, because motion while tracking was lost is unknown.
      const Eigen::Isometry3d map_base = motion ? map_to_base_ * *motion : map_to_base_;
      it = map_from_world_.emplace(map_id, map_base * world_base.inverse()).first;
    }
    map_to_base_ = Orthonormal(it->second * world_base);
    map_to_odom_ = Orthonormal(map_to_base_ * odom_base_.inverse());
  }

  const Eigen::Isometry3d& MapToOdom() const { return map_to_odom_; }
  const Eigen::Isometry3d& OdomToBase() const { return odom_base_; }
  const Eigen::Isometry3d& MapToBase() const { return map_to_base_; }

  // ROS map frame from the coordinates of a SLAM map seen in Update()
  const Eigen::Isometry3d& MapFromWorld(unsigned long map_id) const {
    return map_from_world_.at(map_id);
  }
  // ORB-SLAM3 may clear a young map and restart it under the same number, with new
  // coordinates. The next Update() then places it like a new map.
  void Forget(unsigned long map_id) { map_from_world_.erase(map_id); }
  bool Knows(unsigned long map_id) const { return map_from_world_.count(map_id) > 0; }

 private:
  // Keeps rounding errors from growing over thousands of multiplications
  static Eigen::Isometry3d Orthonormal(const Eigen::Isometry3d& pose) {
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = Eigen::Quaterniond(pose.linear()).normalized().toRotationMatrix();
    result.translation() = pose.translation();
    return result;
  }

  std::map<unsigned long, Eigen::Isometry3d> map_from_world_;
  Eigen::Isometry3d map_to_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d odom_base_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d map_to_base_ = Eigen::Isometry3d::Identity();
};
