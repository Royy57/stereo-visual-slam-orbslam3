// SPDX-License-Identifier: GPL-3.0-or-later
// Headless stereo runner: feeds a recorded sequence to ORB-SLAM3 and saves the
// trajectories, per-frame state and timing, and a run summary.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include <System.h>

#include "dataset.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kExitBadInput = 2;
constexpr int kExitNoTracking = 3;

constexpr char kUsage[] =
    "Usage: stereo_runner --vocabulary FILE --settings FILE --dataset euroc|kitti\n"
    "                     --sequence DIR --output DIR [options]\n"
    "  --playback realtime|fast  pace frames by their timestamps (default) or as fast as possible\n"
    "  --max-frames N            stop after N frames\n"
    "  --viewer                  open the ORB-SLAM3 viewer (needs a display)\n"
    "The output folder must be new or empty.\n"
    "Exit status: 0 success, 2 bad input, 3 SLAM never initialized.\n";

struct Options {
  fs::path vocabulary, settings, sequence, output;
  std::string dataset;
  bool realtime = true;
  bool viewer = false;
  std::size_t max_frames = 0;
};

struct FrameResult {
  double timestamp;
  int state;
  double track_ms;
  double lag_ms;  // how long after its due time processing started
  bool late;      // finished after the next frame was due
};

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << kUsage;
      std::exit(0);
    }
    if (arg == "--viewer") {
      options.viewer = true;
      continue;
    }
    static const std::set<std::string> known = {"--vocabulary", "--settings", "--dataset",
                                                "--sequence",   "--output",   "--playback",
                                                "--max-frames"};
    if (!known.count(arg)) Fail("unknown option " + arg + "\n" + kUsage);
    if (++i == argc) Fail(arg + " needs a value");
    const std::string value = argv[i];
    if (arg == "--vocabulary") options.vocabulary = value;
    if (arg == "--settings") options.settings = value;
    if (arg == "--dataset") options.dataset = value;
    if (arg == "--sequence") options.sequence = value;
    if (arg == "--output") options.output = value;
    if (arg == "--playback") {
      if (value != "realtime" && value != "fast") Fail("--playback must be realtime or fast");
      options.realtime = value == "realtime";
    }
    if (arg == "--max-frames") {
      if (value.empty() || value.size() > 9 ||
          value.find_first_not_of("0123456789") != std::string::npos || std::stoul(value) == 0)
        Fail("--max-frames must be a positive integer");
      options.max_frames = std::stoul(value);
    }
  }
  if (options.vocabulary.empty() || options.settings.empty() || options.dataset.empty() ||
      options.sequence.empty() || options.output.empty())
    Fail(std::string("missing required option\n") + kUsage);
  return options;
}

// ORB-SLAM3 does not detect a missing vocabulary file, so check its header here.
void CheckVocabulary(const fs::path& path) {
  std::ifstream file(path);
  if (!fs::is_regular_file(path) || !file) Fail("cannot read vocabulary: " + path.string());
  int k = 0, levels = 0, scoring = 0, weighting = 0;
  std::string line;
  std::getline(file, line);
  std::istringstream header(line);
  if (!(header >> k >> levels >> scoring >> weighting) || k < 1 || k > 20 || levels < 1 ||
      levels > 10)
    Fail("not an ORB text vocabulary (is it still compressed?): " + path.string());
}

cv::Mat ReadImage(const fs::path& path) {
  cv::Mat image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (image.empty()) Fail("cannot decode image: " + path.string());
  if (image.type() != CV_8UC1) Fail("expected an 8-bit grayscale image: " + path.string());
  return image;
}

// Catch settings that do not belong to the dataset before SLAM starts.
void CheckSettings(const fs::path& path, DatasetType type, const cv::Size& image_size) {
  if (!fs::is_regular_file(path)) Fail("cannot read settings: " + path.string());
  std::string version, camera;
  int width = 0, height = 0;
  try {
    const cv::FileStorage file(path.string(), cv::FileStorage::READ);
    if (!file.isOpened()) Fail("cannot parse settings: " + path.string());
    if (file["File.version"].isString()) version = file["File.version"].string();
    if (file["Camera.type"].isString()) camera = file["Camera.type"].string();
    if (file["Camera.width"].isInt()) width = static_cast<int>(file["Camera.width"]);
    if (file["Camera.height"].isInt()) height = static_cast<int>(file["Camera.height"]);
  } catch (const cv::Exception& error) {
    Fail("cannot parse settings " + path.string() + ": " + error.err);
  }
  if (version != "1.0") Fail("settings need File.version \"1.0\": " + path.string());
  const std::string expected = type == DatasetType::kEuroc ? "PinHole" : "Rectified";
  if (camera != expected)
    Fail("wrong settings for this dataset: Camera.type is '" + camera + "', expected '" +
         expected + "' in " + path.string());
  // KITTI sequences differ by a few pixels while sharing one settings file
  const int tolerance = type == DatasetType::kEuroc ? 0 : 20;
  if (std::abs(width - image_size.width) > tolerance ||
      std::abs(height - image_size.height) > tolerance)
    Fail("wrong settings for this dataset: images are " + std::to_string(image_size.width) + "x" +
         std::to_string(image_size.height) + ", settings say " + std::to_string(width) + "x" +
         std::to_string(height));
}

const char* StateName(int state) {
  switch (state) {
    case ORB_SLAM3::Tracking::NOT_INITIALIZED: return "NOT_INITIALIZED";
    case ORB_SLAM3::Tracking::OK: return "OK";
    case ORB_SLAM3::Tracking::RECENTLY_LOST: return "RECENTLY_LOST";
    case ORB_SLAM3::Tracking::LOST: return "LOST";
    default: return "OTHER";
  }
}

std::string Quote(const std::string& text) {
  std::ostringstream out;
  out << '"';
  for (const char c : text) {
    if (c == '"' || c == '\\')
      out << '\\' << c;
    else if (static_cast<unsigned char>(c) < 0x20)
      out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
    else
      out << c;
  }
  out << '"';
  return out.str();
}

// Nearest-rank percentile
double Percentile(std::vector<double> values, double fraction) {
  if (values.empty()) return 0;
  std::sort(values.begin(), values.end());
  const auto rank = static_cast<std::size_t>(std::ceil(fraction * values.size()));
  return values[std::max<std::size_t>(rank, 1) - 1];
}

std::ofstream OpenOutput(const fs::path& path) {
  std::ofstream file(path);
  if (!file) Fail("cannot write " + path.string());
  file << std::fixed;
  return file;
}

void WritePose(std::ostream& out, const ORB_SLAM3::System::PoseRecord& pose) {
  const auto& t = pose.Twc.translation();
  const auto& q = pose.Twc.unit_quaternion();
  out << std::setprecision(9) << pose.timestamp << ' ' << t.x() << ' ' << t.y() << ' ' << t.z()
      << ' ' << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
}

std::vector<FrameResult> ProcessFrames(ORB_SLAM3::System& slam, const Options& options,
                                       const std::vector<StereoFrame>& frames) {
  std::vector<FrameResult> results;
  results.reserve(frames.size());
  const auto since = [](Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
  };
  Clock::time_point start;
  for (std::size_t i = 0; i < frames.size() && !slam.isShutDown(); ++i) {
    const cv::Mat left = ReadImage(frames[i].left);
    const cv::Mat right = ReadImage(frames[i].right);
    if (left.size() != right.size())
      Fail("left and right sizes differ at " + frames[i].left.string());
    if (i == 0) start = Clock::now();
    const double due = frames[i].timestamp - frames[0].timestamp;
    if (options.realtime)
      std::this_thread::sleep_for(std::chrono::duration<double>(due - since(start)));
    const double lag = options.realtime ? since(start) - due : 0;

    const auto track_start = Clock::now();
    slam.TrackStereo(left, right, frames[i].timestamp);
    const double track = since(track_start);

    const bool late = options.realtime && i + 1 < frames.size() &&
                      since(start) > frames[i + 1].timestamp - frames[0].timestamp;
    results.push_back(
        {frames[i].timestamp, slam.GetTrackingState(), track * 1e3, lag * 1e3, late});
    if ((i + 1) % 500 == 0) std::cout << "frame " << i + 1 << "/" << frames.size() << std::endl;
  }
  return results;
}

int Run(const Options& options) {
  const DatasetType type = ParseDatasetType(options.dataset);
  CheckVocabulary(options.vocabulary);
  StereoSequence sequence = LoadSequence(type, options.sequence);
  CheckSettings(options.settings, type, ReadImage(sequence.frames[0].left).size());
  if (fs::exists(options.output) &&
      !(fs::is_directory(options.output) && fs::is_empty(options.output)))
    Fail("output folder is not empty: " + options.output.string());
  fs::create_directories(options.output);
  fs::copy_file(options.settings, options.output / "settings.yaml");

  const std::size_t available = sequence.frames.size();
  if (options.max_frames && options.max_frames < available)
    sequence.frames.resize(options.max_frames);
  std::cout << "Processing " << sequence.frames.size() << " of " << available << " stereo pairs, "
            << sequence.unpaired << " unpaired images skipped" << std::endl;

  ORB_SLAM3::System slam(options.vocabulary.string(), options.settings.string(),
                         ORB_SLAM3::System::STEREO, options.viewer);
  const std::vector<FrameResult> results = ProcessFrames(slam, options, sequence.frames);
  slam.Shutdown();

  // Poses of frames that were not tracked are guesses, so only state OK counts.
  std::set<double> tracked_stamps;
  std::vector<double> times;
  std::size_t first_ok = results.size(), late = 0;
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (results[i].state == ORB_SLAM3::Tracking::OK) {
      tracked_stamps.insert(results[i].timestamp);
      first_ok = std::min(first_ok, i);
    }
    times.push_back(results[i].track_ms);
    late += results[i].late;
  }

  // Separate maps do not share coordinates. Export the one covering most frames.
  std::map<double, unsigned long> map_of_frame;
  std::map<unsigned long, std::size_t> frames_in_map;
  std::vector<ORB_SLAM3::System::PoseRecord> poses;
  for (const auto& pose : slam.GetFrameTrajectory()) {
    if (!tracked_stamps.count(pose.timestamp)) continue;
    poses.push_back(pose);
    map_of_frame[pose.timestamp] = pose.mapId;
    ++frames_in_map[pose.mapId];
  }
  unsigned long main_map = 0;
  std::size_t main_frames = 0;
  for (const auto& [id, count] : frames_in_map)
    if (count > main_frames) {
      main_map = id;
      main_frames = count;
    }

  std::ofstream camera = OpenOutput(options.output / "camera_trajectory.txt");
  for (const auto& pose : poses)
    if (pose.mapId == main_map) WritePose(camera, pose);
  std::ofstream keyframes = OpenOutput(options.output / "keyframe_trajectory.txt");
  for (const auto& pose : slam.GetKeyFrameTrajectory())
    if (main_frames > 0 && pose.mapId == main_map) WritePose(keyframes, pose);

  std::ofstream table = OpenOutput(options.output / "frames.csv");
  table << "index,timestamp,state,map_id,track_ms,lag_ms,late\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const FrameResult& r = results[i];
    table << i << ',' << std::setprecision(9) << r.timestamp << ',' << StateName(r.state) << ',';
    if (const auto it = map_of_frame.find(r.timestamp); it != map_of_frame.end())
      table << it->second;
    table << ',' << std::setprecision(3) << r.track_ms << ',' << r.lag_ms << ',' << r.late << '\n';
  }

  const std::size_t after_init = results.size() - first_ok;
  const double share = after_init ? double(tracked_stamps.size()) / after_init : 0;
  std::size_t loops = 0, merges = 0;
  std::ostringstream events;
  events << std::fixed << std::setprecision(9);
  for (const auto& event : slam.GetPlaceRecognitions()) {
    events << (loops + merges ? "," : "") << "\n    {\"type\": \""
           << (event.isMerge ? "merge" : "loop") << "\", \"timestamp\": " << event.currentTime
           << ", \"matched_timestamp\": " << event.matchedTime << "}";
    ++(event.isMerge ? merges : loops);
  }
  std::ostringstream maps;
  const auto map_records = slam.GetMapRecords();
  for (std::size_t i = 0; i < map_records.size(); ++i) {
    const auto& map = map_records[i];
    maps << (i ? ", " : "") << "{\"id\": " << map.id << ", \"keyframes\": " << map.keyFrames
         << ", \"map_points\": " << map.mapPoints
         << ", \"tracked_frames\": " << frames_in_map[map.id] << "}";
  }

  std::ofstream json = OpenOutput(options.output / "summary.json");
  json << std::setprecision(6) << "{\n"
       << "  \"orbslam3_commit\": " << Quote(ORBSLAM3_COMMIT) << ",\n"
       << "  \"orbslam3_patch_sha256\": " << Quote(ORBSLAM3_PATCH_SHA256) << ",\n"
       << "  \"dataset\": " << Quote(options.dataset) << ",\n"
       << "  \"sequence\": " << Quote(fs::absolute(options.sequence).string()) << ",\n"
       << "  \"settings_source\": " << Quote(fs::absolute(options.settings).string()) << ",\n"
       << "  \"playback\": \"" << (options.realtime ? "realtime" : "fast") << "\",\n"
       << "  \"frames_available\": " << available << ",\n"
       << "  \"unpaired_images\": " << sequence.unpaired << ",\n"
       << "  \"frames_processed\": " << results.size() << ",\n"
       << "  \"frames_before_init\": " << first_ok << ",\n"
       << "  \"frames_tracked\": " << tracked_stamps.size() << ",\n"
       << "  \"tracked_share_after_init\": " << share << ",\n"
       << "  \"frames_in_trajectory\": " << main_frames << ",\n"
       << "  \"trajectory_map_id\": " << main_map << ",\n"
       << "  \"maps\": [" << maps.str() << "],\n"
       << "  \"loop_closures\": " << loops << ",\n"
       << "  \"map_merges\": " << merges << ",\n"
       << "  \"place_recognitions\": [" << events.str() << (loops + merges ? "\n  " : "") << "],\n"
       << "  \"track_ms_median\": " << Percentile(times, 0.5) << ",\n"
       << "  \"track_ms_p95\": " << Percentile(times, 0.95) << ",\n"
       << "  \"track_ms_max\": " << Percentile(times, 1.0) << ",\n"
       << "  \"late_frames\": " << late << "\n}\n";

  for (std::ofstream* file : {&camera, &keyframes, &table, &json}) {
    file->close();
    if (!*file) Fail("writing results failed in " + options.output.string());
  }

  std::cout << "\nTracked " << tracked_stamps.size() << " of " << after_init
            << " frames after initialization, " << map_records.size() << " map(s), " << loops
            << " loop closure(s), median " << Percentile(times, 0.5) << " ms per frame\n"
            << "Results in " << options.output.string() << std::endl;
  if (main_frames == 0) {
    std::cerr << "error: SLAM never initialized" << std::endl;
    return kExitNoTracking;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(ParseOptions(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << std::endl;
    // A failure during playback leaves ORB-SLAM3 threads running, and normal
    // static destruction would race with them.
    std::_Exit(kExitBadInput);
  }
}
