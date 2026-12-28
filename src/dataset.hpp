// SPDX-License-Identifier: GPL-3.0-or-later
// Stereo sequence listing for the EuRoC ASL folder format and KITTI odometry.
#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

struct StereoFrame {
  double timestamp;  // seconds
  std::filesystem::path left;
  std::filesystem::path right;
};

struct StereoSequence {
  std::vector<StereoFrame> frames;
  std::size_t unpaired = 0;  // images without a partner in the other camera
};

enum class DatasetType { kEuroc, kKitti };

// These throw std::runtime_error with a readable message when the layout is
// wrong, a listed image is missing or timestamps do not increase.
DatasetType ParseDatasetType(const std::string& name);
StereoSequence LoadSequence(DatasetType type, const std::filesystem::path& root);
