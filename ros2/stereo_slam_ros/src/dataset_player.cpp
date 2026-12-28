// SPDX-License-Identifier: GPL-3.0-or-later
// Publishes a EuRoC or KITTI sequence as stereo images, camera info and /clock.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "dataset.hpp"

namespace fs = std::filesystem;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using SteadyClock = std::chrono::steady_clock;

namespace {

struct StereoInfo {
  CameraInfo left, right;
};

void Fill(CameraInfo& info, const cv::Mat& k, const cv::Mat& d, const cv::Mat& r, const cv::Mat& p,
          const std::string& model) {
  info.distortion_model = model;
  info.d.assign(d.begin<double>(), d.end<double>());
  std::copy(k.begin<double>(), k.end<double>(), info.k.begin());
  std::copy(r.begin<double>(), r.end<double>(), info.r.begin());
  std::copy(p.begin<double>(), p.end<double>(), info.p.begin());
}

// calib.txt holds one 3x4 projection matrix per line. Images are already rectified.
StereoInfo ReadKittiInfo(const fs::path& sequence) {
  std::ifstream file(sequence / "calib.txt");
  StereoInfo info;
  int found = 0;
  std::string line;
  while (std::getline(file, line)) {
    std::istringstream words(line);
    std::string name;
    words >> name;
    if (name != "P0:" && name != "P1:") continue;
    cv::Mat p(3, 4, CV_64F);
    for (int i = 0; i < 12; ++i) words >> p.at<double>(i / 4, i % 4);
    if (!words) throw std::runtime_error("bad line in " + (sequence / "calib.txt").string());
    Fill(name == "P0:" ? info.left : info.right, p.colRange(0, 3).clone(),
         cv::Mat::zeros(1, 5, CV_64F), cv::Mat::eye(3, 3, CV_64F), p, "plumb_bob");
    ++found;
  }
  if (found != 2) throw std::runtime_error("no P0 and P1 in " + (sequence / "calib.txt").string());
  return info;
}

// Images are raw, so rectification is computed from both sensor.yaml files.
StereoInfo ReadEurocInfo(const fs::path& sequence) {
  const fs::path mav = fs::is_directory(sequence / "mav0") ? sequence / "mav0" : sequence;
  cv::Mat k[2], d[2], body_from_camera[2];
  cv::Size size;
  for (int i = 0; i < 2; ++i) {
    const YAML::Node sensor =
        YAML::LoadFile((mav / ("cam" + std::to_string(i)) / "sensor.yaml").string());
    const auto f = sensor["intrinsics"].as<std::vector<double>>();
    const auto t = sensor["T_BS"]["data"].as<std::vector<double>>();
    const auto resolution = sensor["resolution"].as<std::vector<int>>();
    if (f.size() != 4 || t.size() != 16 || resolution.size() != 2)
      throw std::runtime_error("unexpected sensor.yaml in " + mav.string());
    k[i] = (cv::Mat_<double>(3, 3) << f[0], 0, f[2], 0, f[1], f[3], 0, 0, 1);
    d[i] = cv::Mat(sensor["distortion_coefficients"].as<std::vector<double>>(), true).t();
    body_from_camera[i] = cv::Mat(t, true).reshape(1, 4);
    size = {resolution[0], resolution[1]};
  }
  const cv::Mat right_from_left = body_from_camera[1].inv() * body_from_camera[0];
  cv::Mat r[2], p[2], q;
  cv::stereoRectify(k[0], d[0], k[1], d[1], size, right_from_left(cv::Rect(0, 0, 3, 3)).clone(),
                    right_from_left(cv::Rect(3, 0, 1, 3)).clone(), r[0], r[1], p[0], p[1], q,
                    cv::CALIB_ZERO_DISPARITY, 0);
  StereoInfo info;
  Fill(info.left, k[0], d[0], r[0], p[0], "plumb_bob");
  Fill(info.right, k[1], d[1], r[1], p[1], "plumb_bob");
  return info;
}

cv::Mat ReadImage(const fs::path& path) {
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
  if (image.empty()) throw std::runtime_error("cannot decode image: " + path.string());
  return image;
}

class DatasetPlayer : public rclcpp::Node {
 public:
  DatasetPlayer() : Node("dataset_player") {
    const std::string dataset = declare_parameter<std::string>("dataset", "kitti");
    const fs::path sequence = declare_parameter<std::string>("sequence", "");
    rate_ = declare_parameter<double>("rate", 1.0);
    // KITTI starts at time zero, which ROS treats as "no time". Shift it.
    offset_ = declare_parameter<double>("time_offset", 0.0);
    const auto limit = declare_parameter<int64_t>("max_frames", 0);
    // SLAM loads for some seconds. Count every node that needs all images.
    subscribers_ = declare_parameter<int64_t>("subscribers", 1);
    frame_ = declare_parameter<std::string>("camera_frame", "camera_left_optical");
    if (!(rate_ > 0)) throw std::runtime_error("rate must be positive");

    const DatasetType type = ParseDatasetType(dataset);
    frames_ = LoadSequence(type, sequence).frames;
    if (limit > 0 && static_cast<std::size_t>(limit) < frames_.size()) frames_.resize(limit);
    if (frames_.front().timestamp + offset_ <= 0)
      throw std::runtime_error("the first timestamp is zero, set time_offset");
    info_ = type == DatasetType::kKitti ? ReadKittiInfo(sequence) : ReadEurocInfo(sequence);

    const auto qos = rclcpp::QoS(20).reliable();
    clock_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::ClockQoS());
    left_ = create_publisher<Image>("stereo/left/image_raw", qos);
    right_ = create_publisher<Image>("stereo/right/image_raw", qos);
    left_info_ = create_publisher<CameraInfo>("stereo/left/camera_info", qos);
    right_info_ = create_publisher<CameraInfo>("stereo/right/camera_info", qos);
  }

  void Play() {
    using namespace std::chrono_literals;
    RCLCPP_INFO(get_logger(), "%zu stereo pairs, waiting for %ld subscribers to both cameras",
                frames_.size(), static_cast<long>(subscribers_));
    const auto connected = [this] {
      return static_cast<int64_t>(
          std::min(left_->get_subscription_count(), right_->get_subscription_count()));
    };
    while (rclcpp::ok() && connected() < subscribers_)
      std::this_thread::sleep_for(50ms);
    std::this_thread::sleep_for(1s);  // let discovery finish in both directions

    const double first = frames_.front().timestamp;
    const auto start = SteadyClock::now() + 200ms;
    double worst_delay = 0;
    std::size_t sent = 0;
    for (const StereoFrame& frame : frames_) {
      const cv::Mat images[2] = {ReadImage(frame.left), ReadImage(frame.right)};
      const auto due = start + std::chrono::duration_cast<SteadyClock::duration>(
                                   std::chrono::duration<double>((frame.timestamp - first) / rate_));
      // Keep /clock moving between frames
      while (rclcpp::ok() && SteadyClock::now() + 10ms < due) {
        const double elapsed =
            std::chrono::duration<double>(SteadyClock::now() - start).count() * rate_;
        if (elapsed > 0) PublishClock(first + elapsed);
        std::this_thread::sleep_for(10ms);
      }
      std::this_thread::sleep_until(due);
      if (!rclcpp::ok()) break;
      worst_delay = std::max(
          worst_delay, std::chrono::duration<double, std::milli>(SteadyClock::now() - due).count());
      PublishClock(frame.timestamp);
      Publish(frame.timestamp, images);
      if (++sent % 500 == 0) RCLCPP_INFO(get_logger(), "frame %zu/%zu", sent, frames_.size());
    }
    if (rclcpp::ok() && !(left_->wait_for_all_acked(10s) && right_->wait_for_all_acked(10s)))
      RCLCPP_WARN(get_logger(), "a subscriber did not confirm all images");
    RCLCPP_INFO(get_logger(), "published %zu stereo pairs, at most %.1f ms behind schedule", sent,
                worst_delay);
  }

 private:
  rclcpp::Time Stamp(double seconds) const {
    return rclcpp::Time(static_cast<int64_t>(std::llround((seconds + offset_) * 1e9)));
  }

  // Never backwards: images carry their own timestamp, /clock is interpolated
  void PublishClock(double seconds) {
    last_clock_ = std::max(last_clock_, seconds);
    rosgraph_msgs::msg::Clock message;
    message.clock = Stamp(last_clock_);
    clock_->publish(message);
  }

  void Publish(double seconds, const cv::Mat (&images)[2]) {
    std_msgs::msg::Header header;
    header.stamp = Stamp(seconds);
    header.frame_id = frame_;
    const auto send = [&header](const cv::Mat& image, CameraInfo info, auto& images_pub,
                                auto& info_pub) {
      info.header = header;
      info.width = image.cols;
      info.height = image.rows;
      info_pub->publish(info);
      images_pub->publish(*cv_bridge::CvImage(header, "mono8", image).toImageMsg());
    };
    send(images[0], info_.left, left_, left_info_);
    send(images[1], info_.right, right_, right_info_);
  }

  int64_t subscribers_ = 1;
  double rate_ = 1, offset_ = 0, last_clock_ = -1e300;
  std::string frame_;
  std::vector<StereoFrame> frames_;
  StereoInfo info_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Publisher<Image>::SharedPtr left_, right_;
  rclcpp::Publisher<CameraInfo>::SharedPtr left_info_, right_info_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    std::make_shared<DatasetPlayer>()->Play();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << std::endl;
    code = 2;
  }
  rclcpp::shutdown();
  return code;
}
