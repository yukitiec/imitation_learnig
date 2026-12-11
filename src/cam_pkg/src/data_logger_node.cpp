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
#include <atomic>
#include <cmath>
#include <condition_variable>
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
#include <thread>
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

struct LogRecord
{
  cam_pkg::msg::SynchronizedImages::ConstSharedPtr images;
  std::int64_t stamp_ns;
  double robot_age;
  double gello_age;
  double pose_age;
  double twist_age;
  double force_age;
  Values robot;
  Values gello;
  Values gripper;
  Values pose;
  Values twist;
  Values force;
  Values raw;
  Values command;
  Values uncertainty;
};

bool finitePrefix(const Values & values, std::size_t count)
{
  return values.size() >= count &&
         std::all_of(
           values.cbegin(), values.cbegin() + static_cast<std::ptrdiff_t>(count),
           [](double value) {return std::isfinite(value);});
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
    writer_queue_capacity_ = declare_parameter<int>("writer_queue_capacity", 8);
    require_robot_ = declare_parameter<bool>("require_robot", true);
    require_gello_ = declare_parameter<bool>("require_gello", true);
    require_pose_ = declare_parameter<bool>("require_pose", true);
    require_twist_ = declare_parameter<bool>("require_twist", true);
    require_force_ = declare_parameter<bool>("require_force", true);

    validateParameters();
    initializeEpisode();
    initializeSubscriptions();
    writer_thread_ = std::thread(&DataLoggerNode::writerLoop, this);
    RCLCPP_INFO(
      get_logger(),
      "Recording episode=%s image_qos=BEST_EFFORT depth=2 writer_queue=%d",
      episode_dir_.c_str(), writer_queue_capacity_);
  }

  ~DataLoggerNode() override
  {
    stop_writer_.store(true);
    writer_condition_.notify_all();
    if (writer_thread_.joinable()) {
      writer_thread_.join();
    }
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
    if (output_root_.empty() || episode_name_.empty() || max_age_sec_ <= 0.0 ||
      max_samples_ < 2 || flush_frames_ < 1 || png_compression_ < 0 ||
      png_compression_ > 9 || writer_queue_capacity_ < 1)
    {
      throw std::invalid_argument("Invalid data-logger parameters");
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
    const auto image_qos = rclcpp::SensorDataQoS().keep_last(2);
    const auto state_qos = rclcpp::SensorDataQoS().keep_last(1000);

    // Must match the refactored BEST_EFFORT camera publisher. The callback
    // performs only nearest-sample lookup and bounded enqueue. PNG compression
    // and disk I/O run on writer_thread_.
    image_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", image_qos,
      [this](cam_pkg::msg::SynchronizedImages::ConstSharedPtr message) {
        enqueueRecord(std::move(message));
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
        const auto & p = message->pose.position;
        const auto & q = message->pose.orientation;
        push(
          pose_samples_, Values{p.x, p.y, p.z, q.x, q.y, q.z, q.w},
          validStamp(message->header.stamp), 7, "pose");
      });
    twist_subscription_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/robot_ee_twist", state_qos,
      [this](geometry_msgs::msg::TwistStamped::ConstSharedPtr message) {
        const auto & l = message->twist.linear;
        const auto & a = message->twist.angular;
        push(
          twist_samples_, Values{l.x, l.y, l.z, a.x, a.y, a.z},
          validStamp(message->header.stamp), kDof, "twist");
      });
    force_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(force_samples_, message->data, now().nanoseconds(), kDof, "force");
      });
    raw_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(raw_samples_, message->data, now().nanoseconds(), kDof, "raw action");
      });
    command_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(command_samples_, message->data, now().nanoseconds(), kDof, "command");
      });
    uncertainty_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learning_uncertainty", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        push(uncertainty_samples_, message->data, now().nanoseconds(), kDof, "uncertainty");
      });
  }

  std::int64_t validStamp(const builtin_interfaces::msg::Time & stamp) const
  {
    const std::int64_t value = rclcpp::Time(stamp).nanoseconds();
    return value > 0 ? value : now().nanoseconds();
  }

  void push(
    std::deque<TimedSample> & queue, const Values & values,
    std::int64_t stamp_ns, std::size_t count, const char * stream_name)
  {
    if (stamp_ns <= 0 || !finitePrefix(values, count)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Rejected invalid %s sample", stream_name);
      return;
    }
    Values sample(values.cbegin(), values.cbegin() + static_cast<std::ptrdiff_t>(count));
    std::lock_guard<std::mutex> lock(samples_mutex_);
    queue.push_back(TimedSample{stamp_ns, std::move(sample)});
    while (queue.size() > static_cast<std::size_t>(max_samples_)) {
      queue.pop_front();
    }
  }

  bool nearest(
    const std::deque<TimedSample> & queue, std::int64_t target_ns,
    std::size_t count, Values & output, double & age_sec) const
  {
    if (queue.empty()) {
      return false;
    }
    const auto sample = std::min_element(
      queue.cbegin(), queue.cend(),
      [target_ns](const TimedSample & left, const TimedSample & right) {
        return std::llabs(left.stamp_ns - target_ns) <
               std::llabs(right.stamp_ns - target_ns);
      });
    age_sec = static_cast<double>(std::llabs(sample->stamp_ns - target_ns)) * 1.0e-9;
    if (age_sec > max_age_sec_ || !finitePrefix(sample->values, count)) {
      return false;
    }
    output.assign(
      sample->values.cbegin(), sample->values.cbegin() + static_cast<std::ptrdiff_t>(count));
    return true;
  }

  static Values missing(std::size_t count)
  {
    return Values(count, std::numeric_limits<double>::quiet_NaN());
  }

  void enqueueRecord(cam_pkg::msg::SynchronizedImages::ConstSharedPtr message)
  {
    const std::int64_t stamp_ns = rclcpp::Time(message->header.stamp).nanoseconds();
    if (stamp_ns <= 0) {
      ++dropped_state_frames_;
      return;
    }

    LogRecord record;
    record.images = std::move(message);
    record.stamp_ns = stamp_ns;
    double optional_age = 0.0;
    bool robot_ok = false;
    bool gello_ok = false;
    bool pose_ok = false;
    bool twist_ok = false;
    bool force_ok = false;
    {
      std::lock_guard<std::mutex> lock(samples_mutex_);
      robot_ok = nearest(robot_samples_, stamp_ns, kDof, record.robot, record.robot_age);
      gello_ok = nearest(gello_samples_, stamp_ns, kDof, record.gello, record.gello_age);
      pose_ok = nearest(pose_samples_, stamp_ns, 7, record.pose, record.pose_age);
      twist_ok = nearest(twist_samples_, stamp_ns, kDof, record.twist, record.twist_age);
      force_ok = nearest(force_samples_, stamp_ns, kDof, record.force, record.force_age);
      if (!nearest(gripper_samples_, stamp_ns, 1, record.gripper, optional_age)) {
        record.gripper = missing(1);
      }
      if (!nearest(raw_samples_, stamp_ns, kDof, record.raw, optional_age)) {
        record.raw = missing(kDof);
      }
      if (!nearest(command_samples_, stamp_ns, kDof, record.command, optional_age)) {
        record.command = missing(kDof);
      }
      if (!nearest(uncertainty_samples_, stamp_ns, kDof, record.uncertainty, optional_age)) {
        record.uncertainty = missing(kDof);
      }
    }

    if ((require_robot_ && !robot_ok) || (require_gello_ && !gello_ok) ||
      (require_pose_ && !pose_ok) || (require_twist_ && !twist_ok) ||
      (require_force_ && !force_ok))
    {
      ++dropped_state_frames_;
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Dropped image: robot=%d gello=%d pose=%d twist=%d force=%d",
        robot_ok, gello_ok, pose_ok, twist_ok, force_ok);
      return;
    }
    if (!robot_ok) {record.robot = missing(kDof); record.robot_age = NAN;}
    if (!gello_ok) {record.gello = missing(kDof); record.gello_age = NAN;}
    if (!pose_ok) {record.pose = missing(7); record.pose_age = NAN;}
    if (!twist_ok) {record.twist = missing(kDof); record.twist_age = NAN;}
    if (!force_ok) {record.force = missing(kDof); record.force_age = NAN;}

    {
      std::lock_guard<std::mutex> lock(writer_mutex_);
      // Logging must never backpressure camera DDS. Drop the oldest unwritten
      // record when disk/PNG compression cannot sustain the camera rate.
      if (writer_queue_.size() >= static_cast<std::size_t>(writer_queue_capacity_)) {
        writer_queue_.pop_front();
        ++dropped_writer_frames_;
      }
      writer_queue_.push_back(std::move(record));
    }
    writer_condition_.notify_one();
  }

  void writerLoop()
  {
    while (true) {
      LogRecord record;
      {
        std::unique_lock<std::mutex> lock(writer_mutex_);
        writer_condition_.wait(lock, [this]() {
          return stop_writer_.load() || !writer_queue_.empty();
        });
        if (writer_queue_.empty() && stop_writer_.load()) {
          break;
        }
        record = std::move(writer_queue_.front());
        writer_queue_.pop_front();
      }
      try {
        writeFrame(record);
      } catch (const std::exception & exception) {
        ++write_failures_;
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 2000, "Logging failed: %s", exception.what());
      }
    }
  }

  void writeFrame(const LogRecord & record)
  {
    const std::string index = padded(frame_count_);
    const fs::path relative1 = fs::path("images") / "image1" / (index + ".png");
    const fs::path relative2 = fs::path("images") / "image2" / (index + ".png");
    const cv::Mat image1 = cv_bridge::toCvCopy(
      record.images->image1, record.images->image1.encoding)->image;
    const cv::Mat image2 = cv_bridge::toCvCopy(
      record.images->image2, record.images->image2.encoding)->image;
    if (image1.empty() || image2.empty()) {
      throw std::runtime_error("Received empty synchronized image");
    }
    const std::vector<int> options{cv::IMWRITE_PNG_COMPRESSION, png_compression_};
    if (!cv::imwrite((episode_dir_ / relative1).string(), image1, options)) {
      throw std::runtime_error("Failed to write image1");
    }
    if (!cv::imwrite((episode_dir_ / relative2).string(), image2, options)) {
      fs::remove(episode_dir_ / relative1);
      throw std::runtime_error("Failed to write image2");
    }
    if (!started_) {
      first_stamp_ns_ = record.stamp_ns;
      started_ = true;
    }

    csv_ << std::fixed << std::setprecision(9)
         << static_cast<double>(record.stamp_ns - first_stamp_ns_) * 1.0e-9 << ','
         << frame_count_ << ',' << record.stamp_ns << ','
         << csvEscape(record.images->source) << ','
         << csvEscape(record.images->image1_name) << ','
         << csvEscape(record.images->image2_name) << ','
         << record.images->synchronization_error_sec << ','
         << record.robot_age << ',' << record.gello_age << ',' << record.pose_age << ','
         << record.twist_age << ',' << record.force_age << ',';
    writeValues(record.gello);
    writeValues(record.gripper);
    writeValues(record.robot);
    writeValues(record.pose);
    writeValues(record.twist);
    writeValues(record.force);
    writeValues(record.raw);
    writeValues(record.command);
    writeValues(record.uncertainty);
    csv_ << csvEscape(relative1.generic_string()) << ','
         << csvEscape(relative2.generic_string()) << '\n';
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
    for (double value : values) {
      csv_ << value << ',';
    }
  }

  static std::string padded(std::uint64_t value)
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
    std::string escaped{"\""};
    for (char character : value) {
      if (character == '\"') {escaped.push_back('\"');}
      escaped.push_back(character);
    }
    escaped.push_back('\"');
    return escaped;
  }

  void writeHeader()
  {
    csv_ << "time,frame_index,stamp_ns,camera_source,image1_name,image2_name,"
            "sync_error_sec,robot_age_sec,gello_age_sec,pose_age_sec,twist_age_sec,force_age_sec,";
    for (std::size_t i = 0; i < kDof; ++i) {csv_ << "q_gello_" << i << ',';}
    csv_ << "gripper_gello,";
    for (std::size_t i = 0; i < kDof; ++i) {csv_ << "q_robot_" << i << ',';}
    csv_ << "ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,"
            "ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,fx,fy,fz,tx,ty,tz,";
    for (std::size_t i = 0; i < kDof; ++i) {csv_ << "learned_qdot_raw_" << i << ',';}
    for (std::size_t i = 0; i < kDof; ++i) {csv_ << "robot_qdot_cmd_" << i << ',';}
    for (std::size_t i = 0; i < kDof; ++i) {csv_ << "learning_uncertainty_" << i << ',';}
    csv_ << "image1_path,image2_path\n";
  }

  void writeMetadata() const
  {
    if (episode_dir_.empty()) {return;}
    std::ofstream metadata(episode_dir_ / "metadata.json", std::ios::out | std::ios::trunc);
    if (!metadata.is_open()) {
      throw std::runtime_error("Cannot write metadata.json");
    }
    metadata << "{\n"
             << "  \"frames\": " << frame_count_ << ",\n"
             << "  \"dropped_state_frames\": " << dropped_state_frames_.load() << ",\n"
             << "  \"dropped_writer_frames\": " << dropped_writer_frames_.load() << ",\n"
             << "  \"write_failures\": " << write_failures_.load() << ",\n"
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
  int writer_queue_capacity_{8};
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
  std::atomic<std::uint64_t> dropped_state_frames_{0};
  std::atomic<std::uint64_t> dropped_writer_frames_{0};
  std::atomic<std::uint64_t> write_failures_{0};

  std::deque<TimedSample> robot_samples_, gello_samples_, gripper_samples_;
  std::deque<TimedSample> pose_samples_, twist_samples_, force_samples_;
  std::deque<TimedSample> raw_samples_, command_samples_, uncertainty_samples_;

  std::atomic<bool> stop_writer_{false};
  std::thread writer_thread_;
  std::mutex writer_mutex_;
  std::condition_variable writer_condition_;
  std::deque<LogRecord> writer_queue_;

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
  rclcpp::executors::MultiThreadedExecutor executor;
  auto node = std::make_shared<cam_pkg::DataLoggerNode>();
  executor.add_node(node);
  executor.spin();
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
