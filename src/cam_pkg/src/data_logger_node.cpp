#include <rclcpp/rclcpp.hpp>

#include <builtin_interfaces/msg/time.hpp>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "cam_pkg/msg/synchronized_images.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace cam_pkg
{
namespace
{
constexpr std::size_t kDof = 6;
using Values = std::vector<double>;

struct TimedSample
{
  std::int64_t stamp_ns;
  Values values;
};

bool finitePrefix(const Values & values, const std::size_t count)
{
  return values.size() >= count &&
         std::all_of(
    values.cbegin(), values.cbegin() + static_cast<std::ptrdiff_t>(count),
    [](const double value) {return std::isfinite(value);});
}
}  // namespace

class DataLoggerNode final : public rclcpp::Node
{
public:
  DataLoggerNode()
  : Node("data_logger_node")
  {
    output_root_ = declare_parameter<std::string>("output_root", "/gello/datasets");
    episode_name_ = declare_parameter<std::string>("episode_name", "episode_000000");
    max_age_sec_ = declare_parameter<double>("max_state_age_sec", 0.050);
    max_samples_ = declare_parameter<int>("maximum_buffer_samples", 4000);
    flush_frames_ = declare_parameter<int>("flush_every_n_frames", 30);
    png_compression_ = declare_parameter<int>("png_compression", 2);
    require_robot_ = declare_parameter<bool>("require_robot", true);
    require_gello_ = declare_parameter<bool>("require_gello", true);
    require_pose_ = declare_parameter<bool>("require_pose", true);
    require_twist_ = declare_parameter<bool>("require_twist", true);
    require_force_ = declare_parameter<bool>("require_force", true);

    validateParameters();
    initializeEpisode();
    initializeSubscriptions();

    RCLCPP_INFO(
      get_logger(), "Recording synchronized episode: %s", episode_dir_.c_str());
  }

  ~DataLoggerNode() override
  {
    if (csv_.is_open()) {
      csv_.flush();
      csv_.close();
    }

    try {
      writeMetadata();
    } catch (const std::exception & exception) {
      RCLCPP_ERROR(get_logger(), "Failed to write metadata: %s", exception.what());
    }
  }

private:
  void validateParameters() const
  {
    if (output_root_.empty() || episode_name_.empty()) {
      throw std::invalid_argument("output_root and episode_name must not be empty");
    }
    if (max_age_sec_ <= 0.0) {
      throw std::invalid_argument("max_state_age_sec must be greater than zero");
    }
    if (max_samples_ < 2) {
      throw std::invalid_argument("maximum_buffer_samples must be at least 2");
    }
    if (flush_frames_ < 1) {
      throw std::invalid_argument("flush_every_n_frames must be at least 1");
    }
    if (png_compression_ < 0 || png_compression_ > 9) {
      throw std::invalid_argument("png_compression must be in [0, 9]");
    }
  }

  void initializeEpisode()
  {
    episode_dir_ = fs::path(output_root_) / episode_name_;
    image1_dir_ = episode_dir_ / "images" / "image1";
    image2_dir_ = episode_dir_ / "images" / "image2";
    const fs::path csv_path = episode_dir_ / "data.csv";

    if (fs::exists(csv_path)) {
      throw std::runtime_error("Episode already exists: " + episode_dir_.string());
    }

    fs::create_directories(image1_dir_);
    fs::create_directories(image2_dir_);

    csv_.open(csv_path, std::ios::out | std::ios::trunc);
    if (!csv_.is_open()) {
      throw std::runtime_error("Cannot create CSV file: " + csv_path.string());
    }

    writeHeader();
    csv_.flush();
  }

  void initializeSubscriptions()
  {
    const auto state_qos = rclcpp::SensorDataQoS().keep_last(1000);

    image_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", rclcpp::QoS(120).reliable(),
      [this](cam_pkg::msg::SynchronizedImages::ConstSharedPtr message) {
        record(*message);
      });

    robot_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", state_qos,
      [this](sensor_msgs::msg::JointState::ConstSharedPtr message) {
        push(robot_samples_, message->position, validStamp(message->header.stamp), kDof, "robot");
      });

    gello_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/q_gello", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(gello_samples_, message->data, now().nanoseconds(), kDof, "gello");
      });

    gripper_subscription_ = create_subscription<std_msgs::msg::Float64>(
      "/gripper_gello", state_qos,
      [this](std_msgs::msg::Float64::ConstSharedPtr message) {
        push(gripper_samples_, Values{message->data}, now().nanoseconds(), 1, "gripper");
      });

    pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/robot_ee_pose", state_qos,
      [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr message) {
        const auto & position = message->pose.position;
        const auto & orientation = message->pose.orientation;
        push(
          pose_samples_,
          Values{
            position.x, position.y, position.z,
            orientation.x, orientation.y, orientation.z, orientation.w},
          validStamp(message->header.stamp), 7, "pose");
      });

    twist_subscription_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/robot_ee_twist", state_qos,
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) {
        const auto & linear = message->twist.linear;
        const auto & angular = message->twist.angular;
        push(
          twist_samples_,
          Values{linear.x, linear.y, linear.z, angular.x, angular.y, angular.z},
          validStamp(message->header.stamp), kDof, "twist");
      });

    force_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(force_samples_, message->data, now().nanoseconds(), kDof, "force");
      });

    raw_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", rclcpp::QoS(10),
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(raw_samples_, message->data, now().nanoseconds(), kDof, "raw action");
      });

    command_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", rclcpp::QoS(10),
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(command_samples_, message->data, now().nanoseconds(), kDof, "command");
      });

    uncertainty_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learning_uncertainty", rclcpp::QoS(10),
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(
          uncertainty_samples_, message->data, now().nanoseconds(), kDof,
          "uncertainty");
      });
  }

  std::int64_t validStamp(const builtin_interfaces::msg::Time & stamp) const
  {
    const std::int64_t stamp_ns = rclcpp::Time(stamp).nanoseconds();
    return stamp_ns > 0 ? stamp_ns : now().nanoseconds();
  }

  void push(
    std::deque<TimedSample> & queue, const Values & values, const std::int64_t stamp_ns,
    const std::size_t count, const char * stream_name)
  {
    if (stamp_ns <= 0 || !finitePrefix(values, count)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Rejected invalid %s sample", stream_name);
      return;
    }

    Values sample(values.cbegin(), values.cbegin() + static_cast<std::ptrdiff_t>(count));
    std::lock_guard<std::mutex> lock(samples_mutex_);
    queue.push_back(TimedSample{stamp_ns, std::move(sample)});

    const auto maximum = static_cast<std::size_t>(max_samples_);
    while (queue.size() > maximum) {
      queue.pop_front();
    }
  }

  bool nearest(
    const std::deque<TimedSample> & queue, const std::int64_t target_ns,
    const std::size_t count, Values & output, double & age_sec) const
  {
    if (queue.empty()) {
      return false;
    }

    const auto nearest_sample = std::min_element(
      queue.cbegin(), queue.cend(),
      [target_ns](const TimedSample & left, const TimedSample & right) {
        return std::llabs(left.stamp_ns - target_ns) <
               std::llabs(right.stamp_ns - target_ns);
      });

    age_sec = static_cast<double>(std::llabs(nearest_sample->stamp_ns - target_ns)) * 1.0e-9;
    if (age_sec > max_age_sec_ || !finitePrefix(nearest_sample->values, count)) {
      return false;
    }

    output.assign(
      nearest_sample->values.cbegin(),
      nearest_sample->values.cbegin() + static_cast<std::ptrdiff_t>(count));
    return true;
  }

  static Values missing(const std::size_t count)
  {
    return Values(count, std::numeric_limits<double>::quiet_NaN());
  }

  void record(const cam_pkg::msg::SynchronizedImages & message)
  {
    const std::int64_t stamp_ns = rclcpp::Time(message.header.stamp).nanoseconds();
    if (stamp_ns <= 0) {
      ++dropped_frames_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Dropped image with a non-positive timestamp");
      return;
    }

    Values robot;
    Values gello;
    Values gripper;
    Values pose;
    Values twist;
    Values force;
    Values raw;
    Values command;
    Values uncertainty;

    double robot_age = 0.0;
    double gello_age = 0.0;
    double pose_age = 0.0;
    double twist_age = 0.0;
    double force_age = 0.0;
    double optional_age = 0.0;

    bool robot_ok = false;
    bool gello_ok = false;
    bool pose_ok = false;
    bool twist_ok = false;
    bool force_ok = false;

    {
      std::lock_guard<std::mutex> lock(samples_mutex_);
      robot_ok = nearest(robot_samples_, stamp_ns, kDof, robot, robot_age);
      gello_ok = nearest(gello_samples_, stamp_ns, kDof, gello, gello_age);
      pose_ok = nearest(pose_samples_, stamp_ns, 7, pose, pose_age);
      twist_ok = nearest(twist_samples_, stamp_ns, kDof, twist, twist_age);
      force_ok = nearest(force_samples_, stamp_ns, kDof, force, force_age);

      if (!nearest(gripper_samples_, stamp_ns, 1, gripper, optional_age)) {
        gripper = missing(1);
      }
      if (!nearest(raw_samples_, stamp_ns, kDof, raw, optional_age)) {
        raw = missing(kDof);
      }
      if (!nearest(command_samples_, stamp_ns, kDof, command, optional_age)) {
        command = missing(kDof);
      }
      if (!nearest(uncertainty_samples_, stamp_ns, kDof, uncertainty, optional_age)) {
        uncertainty = missing(kDof);
      }
    }

    const bool missing_required_stream =
      (require_robot_ && !robot_ok) ||
      (require_gello_ && !gello_ok) ||
      (require_pose_ && !pose_ok) ||
      (require_twist_ && !twist_ok) ||
      (require_force_ && !force_ok);

    if (missing_required_stream) {
      ++dropped_frames_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Dropped image: robot=%d gello=%d pose=%d twist=%d force=%d",
        static_cast<int>(robot_ok), static_cast<int>(gello_ok),
        static_cast<int>(pose_ok), static_cast<int>(twist_ok),
        static_cast<int>(force_ok));
      return;
    }

    if (!robot_ok) {
      robot = missing(kDof);
    }
    if (!gello_ok) {
      gello = missing(kDof);
    }
    if (!pose_ok) {
      pose = missing(7);
    }
    if (!twist_ok) {
      twist = missing(kDof);
    }
    if (!force_ok) {
      force = missing(kDof);
    }

    try {
      writeFrame(
        message, stamp_ns, robot_age, gello_age, pose_age, twist_age, force_age,
        robot, gello, gripper, pose, twist, force, raw, command, uncertainty);
    } catch (const std::exception & exception) {
      ++dropped_frames_;
      RCLCPP_ERROR(get_logger(), "Logging failed: %s", exception.what());
    }
  }

  void writeFrame(
    const cam_pkg::msg::SynchronizedImages & message, const std::int64_t stamp_ns,
    const double robot_age, const double gello_age, const double pose_age,
    const double twist_age, const double force_age, const Values & robot,
    const Values & gello, const Values & gripper, const Values & pose,
    const Values & twist, const Values & force, const Values & raw,
    const Values & command, const Values & uncertainty)
  {
    const std::string index = padded(frame_count_);
    const fs::path relative_image1 = fs::path("images") / "image1" / (index + ".png");
    const fs::path relative_image2 = fs::path("images") / "image2" / (index + ".png");

    const cv::Mat image1 =
      cv_bridge::toCvCopy(message.image1, message.image1.encoding)->image;
    const cv::Mat image2 =
      cv_bridge::toCvCopy(message.image2, message.image2.encoding)->image;
    if (image1.empty() || image2.empty()) {
      throw std::runtime_error("Received an empty synchronized image");
    }

    const std::vector<int> write_options{cv::IMWRITE_PNG_COMPRESSION, png_compression_};
    if (!cv::imwrite((episode_dir_ / relative_image1).string(), image1, write_options)) {
      throw std::runtime_error("Failed to write image1");
    }
    if (!cv::imwrite((episode_dir_ / relative_image2).string(), image2, write_options)) {
      fs::remove(episode_dir_ / relative_image1);
      throw std::runtime_error("Failed to write image2");
    }

    if (!started_) {
      first_stamp_ns_ = stamp_ns;
      started_ = true;
    }

    csv_ << std::fixed << std::setprecision(9)
         << static_cast<double>(stamp_ns - first_stamp_ns_) * 1.0e-9 << ','
         << frame_count_ << ',' << stamp_ns << ','
         << csvEscape(message.source) << ','
         << csvEscape(message.image1_name) << ','
         << csvEscape(message.image2_name) << ','
         << message.synchronization_error_sec << ','
         << robot_age << ',' << gello_age << ',' << pose_age << ','
         << twist_age << ',' << force_age << ',';

    writeValues(gello);
    writeValues(gripper);
    writeValues(robot);
    writeValues(pose);
    writeValues(twist);
    writeValues(force);
    writeValues(raw);
    writeValues(command);
    writeValues(uncertainty);

    csv_ << csvEscape(relative_image1.generic_string()) << ','
         << csvEscape(relative_image2.generic_string()) << '\n';

    if (!csv_) {
      throw std::runtime_error("CSV write failed");
    }

    ++frame_count_;
    if (frame_count_ % static_cast<std::uint64_t>(flush_frames_) == 0U) {
      csv_.flush();
      if (!csv_) {
        throw std::runtime_error("CSV flush failed");
      }
    }
  }

  void writeValues(const Values & values)
  {
    for (const double value : values) {
      csv_ << value << ',';
    }
  }

  static std::string padded(const std::uint64_t value)
  {
    std::ostringstream stream;
    stream << std::setw(10) << std::setfill('0') << value;
    return stream.str();
  }

  static std::string csvEscape(const std::string & value)
  {
    if (value.find_first_of(",\"\n\r") == std::string::npos) {
      return value;
    }

    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (const char character : value) {
      if (character == '"') {
        escaped.push_back('"');
      }
      escaped.push_back(character);
    }
    escaped.push_back('"');
    return escaped;
  }

  void writeHeader()
  {
    csv_ << "time,frame_index,stamp_ns,camera_source,image1_name,image2_name,"
            "sync_error_sec,robot_age_sec,gello_age_sec,pose_age_sec,"
            "twist_age_sec,force_age_sec,";

    for (std::size_t index = 0; index < kDof; ++index) {
      csv_ << "q_gello_" << index << ',';
    }
    csv_ << "gripper_gello,";

    for (std::size_t index = 0; index < kDof; ++index) {
      csv_ << "q_robot_" << index << ',';
    }

    csv_ << "ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,"
            "ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,"
            "fx,fy,fz,tx,ty,tz,";

    for (std::size_t index = 0; index < kDof; ++index) {
      csv_ << "learned_qdot_raw_" << index << ',';
    }
    for (std::size_t index = 0; index < kDof; ++index) {
      csv_ << "robot_qdot_cmd_" << index << ',';
    }
    for (std::size_t index = 0; index < kDof; ++index) {
      csv_ << "learning_uncertainty_" << index << ',';
    }

    csv_ << "image1_path,image2_path\n";
  }

  void writeMetadata() const
  {
    if (episode_dir_.empty()) {
      return;
    }

    const fs::path metadata_path = episode_dir_ / "metadata.json";
    std::ofstream metadata(metadata_path, std::ios::out | std::ios::trunc);
    if (!metadata.is_open()) {
      throw std::runtime_error("Cannot create metadata file: " + metadata_path.string());
    }

    metadata << "{\n"
             << "  \"frames\": " << frame_count_ << ",\n"
             << "  \"dropped_frames\": " << dropped_frames_ << ",\n"
             << "  \"max_state_age_sec\": " << max_age_sec_ << "\n"
             << "}\n";
  }

  std::string output_root_;
  std::string episode_name_;
  fs::path episode_dir_;
  fs::path image1_dir_;
  fs::path image2_dir_;

  double max_age_sec_{0.05};
  int max_samples_{4000};
  int flush_frames_{30};
  int png_compression_{2};
  bool require_robot_{true};
  bool require_gello_{true};
  bool require_pose_{true};
  bool require_twist_{true};
  bool require_force_{true};

  std::ofstream csv_;
  mutable std::mutex samples_mutex_;
  bool started_{false};
  std::int64_t first_stamp_ns_{0};
  std::uint64_t frame_count_{0};
  std::uint64_t dropped_frames_{0};

  std::deque<TimedSample> robot_samples_;
  std::deque<TimedSample> gello_samples_;
  std::deque<TimedSample> gripper_samples_;
  std::deque<TimedSample> pose_samples_;
  std::deque<TimedSample> twist_samples_;
  std::deque<TimedSample> force_samples_;
  std::deque<TimedSample> raw_samples_;
  std::deque<TimedSample> command_samples_;
  std::deque<TimedSample> uncertainty_samples_;

  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr image_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr gello_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gripper_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr force_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr raw_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr command_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr uncertainty_subscription_;
};
}  // namespace cam_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<cam_pkg::DataLoggerNode>());
  rclcpp::shutdown();
  return 0;
}
