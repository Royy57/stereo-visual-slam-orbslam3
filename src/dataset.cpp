// SPDX-License-Identifier: GPL-3.0-or-later
#include "dataset.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

std::ifstream OpenText(const fs::path& path, const std::string& layout) {
  std::ifstream file(path);
  if (!fs::is_regular_file(path) || !file)
    Fail("cannot read " + path.string() + " (expected layout: " + layout + ")");
  return file;
}

void StripCarriageReturn(std::string& line) {
  if (!line.empty() && line.back() == '\r') line.pop_back();
}

constexpr char kEurocLayout[] = "<sequence>/mav0/cam{0,1}/data.csv and data/*.png";
constexpr char kKittiLayout[] = "<sequence>/times.txt and image_{0,1}/000000.png";

// data.csv holds "timestamp [ns],filename" after a '#' header line.
std::map<std::int64_t, fs::path> ReadEurocCamera(const fs::path& camera) {
  const fs::path csv = camera / "data.csv";
  std::ifstream file = OpenText(csv, kEurocLayout);
  std::map<std::int64_t, fs::path> images;
  std::string line;
  for (int number = 1; std::getline(file, line); ++number) {
    StripCarriageReturn(line);
    if (line.empty() || line[0] == '#') continue;
    const std::string where = csv.string() + ":" + std::to_string(number);
    const auto comma = line.find(',');
    if (comma == std::string::npos || comma + 1 == line.size())
      Fail(where + ": expected 'timestamp,filename'");
    std::int64_t stamp = 0;
    std::size_t used = 0;
    try {
      stamp = std::stoll(line.substr(0, comma), &used);
    } catch (const std::exception&) {
    }
    if (used == 0 || used != comma) Fail(where + ": bad timestamp");
    if (!images.empty() && stamp <= images.rbegin()->first)
      Fail(where + ": timestamps do not increase");
    images.emplace(stamp, camera / "data" / line.substr(comma + 1));
  }
  return images;
}

StereoSequence LoadEuroc(const fs::path& root) {
  const fs::path mav = fs::is_directory(root / "mav0") ? root / "mav0" : root;
  const auto left = ReadEurocCamera(mav / "cam0");
  const auto right = ReadEurocCamera(mav / "cam1");
  StereoSequence sequence;
  for (const auto& [stamp, path] : left) {
    const auto match = right.find(stamp);
    if (match != right.end())
      sequence.frames.push_back({static_cast<double>(stamp) / 1e9, path, match->second});
  }
  sequence.unpaired = left.size() + right.size() - 2 * sequence.frames.size();
  return sequence;
}

StereoSequence LoadKitti(const fs::path& root) {
  const fs::path times = root / "times.txt";
  std::ifstream file = OpenText(times, kKittiLayout);
  StereoSequence sequence;
  double stamp = 0;
  while (file >> stamp) {
    if (!sequence.frames.empty() && stamp <= sequence.frames.back().timestamp)
      Fail(times.string() + ": timestamps do not increase at entry " +
           std::to_string(sequence.frames.size()));
    char name[32];
    std::snprintf(name, sizeof(name), "%06zu.png", sequence.frames.size());
    sequence.frames.push_back({stamp, root / "image_0" / name, root / "image_1" / name});
  }
  if (!file.eof())
    Fail(times.string() + ": bad timestamp at entry " + std::to_string(sequence.frames.size()));
  return sequence;
}

}  // namespace

DatasetType ParseDatasetType(const std::string& name) {
  if (name == "euroc") return DatasetType::kEuroc;
  if (name == "kitti") return DatasetType::kKitti;
  Fail("unknown dataset type '" + name + "', expected euroc or kitti");
}

StereoSequence LoadSequence(DatasetType type, const fs::path& root) {
  if (!fs::is_directory(root)) Fail("sequence folder not found: " + root.string());
  StereoSequence sequence = type == DatasetType::kEuroc ? LoadEuroc(root) : LoadKitti(root);
  if (sequence.frames.empty()) Fail("no stereo pairs found in " + root.string());
  for (const StereoFrame& frame : sequence.frames)
    for (const fs::path& image : {frame.left, frame.right})
      if (!fs::is_regular_file(image)) Fail("missing image: " + image.string());
  return sequence;
}
