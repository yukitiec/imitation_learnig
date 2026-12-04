#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cam_pkg/msg/synchronized_images.hpp"

namespace fs = std::filesystem;

namespace cam_pkg
{
namespace
{
constexpr std::size_t DOF = 6;

struct TimedSample
{
  rclcpp::Time stamp;
  std::vector<double> values;
};
}  // namespace

class DataLoggerNode : public rclcpp::Node
{
public:
  DataLoggerNode()
  : Node("data_logger_node")
  {
    output_root_ = declare_parameter<std::string>("output_root", "/gello/datasets");
    episode_name_ = declare_parameter<std::string>("episode_name", "episode_000000");
    maximum_state_age_sec_ = declare_parameter<double>("max_state_age_sec", 0.050);
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 95);
    flush_every_n_frames_ = declare_parameter<int>("flush_every_n_frames", 30);
    maximum_buffer_samples_ = declare_parameter<int>("maximum_buffer_samples", 2000);

    if (maximum_state_age_sec_ <= 0.0 || jpeg_quality_ < 1 || jpeg_quality_ > 100 ||
      flush_every_n_frames_ < 1 || maximum_buffer_samples_ < 2)
    {
      throw std::invalid_argument("Invalid data logger parameter");
    }

    episode_directory_ = fs::path(output_root_) / episode_name_;
    image1_directory_ = episode_directory_ / "images" / "image1";
    image2_directory_ = episode_directory_ / "images" / "image2";
    if (fs::exists(episode_directory_ / "data.csv")) {
      throw std::runtime_error("Episode already exists: " + episode_directory_.string());
    }
    fs::create_directories(image1_directory_);
    fs::create_directories(image2_directory_);

    csv_.open(episode_directory_ / "data.csv", std::ios::out);
    if (!csv_.is_open()) {
      throw std::runtime_error("Could not create data.csv");
    }
    writeHeader();

    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(1000);
    pair_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", rclcpp::QoS(120).reliable(),
      [this](const cam_pkg::msg::SynchronizedImages::SharedPtr message) {
        pairCallback(message);
      });
    gello_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/q_gello", sensor_qos,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        pushSample(gello_samples_, message->data, now());
      });
    gripper_subscription_ = create_subscription<std_msgs::msg::Float64>(
      "/gripper_gello", sensor_qos,
      [this](const std_msgs::msg::Float64::SharedPtr message) {
        pushSample(gripper_samples_, {message->data}, now());
      });
    robot_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", sensor_qos,
      [this](const sensor_msgs::msg::JointState::SharedPtr message) {
        pushSample(robot_samples_, message->position, rclcpp::Time(message->header.stamp));
      });
    pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/robot_ee_pose", sensor_qos,
      [this](const geometry_msgs::msg::PoseStamped::SharedPtr message) {
        pushSample(pose_samples_, {
          message->pose.position.x, message->pose.position.y, message->pose.position.z,
          message->pose.orientation.x, message->pose.orientation.y,
          message->pose.orientation.z, message->pose.orientation.w},
          rclcpp::Time(message->header.stamp));
      });
    twist_subscription_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/robot_ee_twist", sensor_qos,
      [this](const geometry_msgs::msg::TwistStamped::SharedPtr message) {
        pushSample(twist_samples_, {
          message->twist.linear.x, message->twist.linear.y, message->twist.linear.z,
          message->twist.angular.x, message->twist.angular.y, message->twist.angular.z},
          rclcpp::Time(message->header.stamp));
      });
    force_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", sensor_qos,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        pushSample(force_samples_, message->data, now());
      });

    RCLCPP_INFO(get_logger(), "Recording episode to %s", episode_directory_.c_str());
  }

  ~DataLoggerNode() override
  {
    if (csv_.is_open()) {
      csv_.flush();
      csv_.close();
    }
    writeMetadata();
  }

private:
  void pushSample(
    std::deque<TimedSample> & queue,
    const std::vector<double> & values,
    const rclcpp::Time & stamp)
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    queue.push_back({stamp, values});
    while (queue.size() > static_cast<std::size_t>(maximum_buffer_samples_)) {
      queue.pop_front();
    }
  }

  std::vector<double> nearestSample(
    const std::deque<TimedSample> & queue,
    const rclcpp::Time & target,
    std::size_t required_size) const
  {
    std::vector<double> missing(required_size, std::numeric_limits<double>::quiet_NaN());
    if (queue.empty()) {
      return missing;
    }
    const auto iterator = std::min_element(
      queue.begin(), queue.end(),
      [&target](const TimedSample & left, const TimedSample & right) {
        return std::abs((left.stamp - target).seconds()) <
               std::abs((right.stamp - target).seconds());
      });
    if (std::abs((iterator->stamp - target).seconds()) > maximum_state_age_sec_ ||
      iterator->values.size() < required_size)
    {
      return missing;
    }
    return std::vector<double>(
      iterator->values.begin(), iterator->values.begin() +
      static_cast<std::ptrdiff_t>(required_size));
  }

  void pairCallback(const cam_pkg::msg::SynchronizedImages::SharedPtr message)
  {
    try {
      std::vector<double> q_gello, gripper, q_robot, pose, twist, wrench;
      const rclcpp::Time stamp(message->header.stamp);
      {
        std::lock_guard<std::mutex> lock(data_mutex_);
        q_gello = nearestSample(gello_samples_, stamp, DOF);
        gripper = nearestSample(gripper_samples_, stamp, 1);
        q_robot = nearestSample(robot_samples_, stamp, DOF);
        pose = nearestSample(pose_samples_, stamp, 7);
        twist = nearestSample(twist_samples_, stamp, DOF);
        wrench = nearestSample(force_samples_, stamp, DOF);
      }

      if (!started_) {
        first_stamp_ = stamp;
        started_ = true;
      }

      const std::string index = paddedIndex(message->frame_index);
      const bool realsense = message->source == "realsense";
      const fs::path relative1 = fs::path("images/image1") /
        (index + (realsense ? ".jpg" : ".png"));
      const fs::path relative2 = fs::path("images/image2") / (index + ".png");

      const cv::Mat image1 = cv_bridge::toCvCopy(
        message->image1, message->image1.encoding)->image;
      const cv::Mat image2 = cv_bridge::toCvCopy(
        message->image2, message->image2.encoding)->image;
      const std::vector<int> jpeg_parameters = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};

      if (!cv::imwrite((episode_directory_ / relative1).string(), image1, jpeg_parameters) ||
        !cv::imwrite((episode_directory_ / relative2).string(), image2))
      {
        throw std::runtime_error("Image write failed for frame " + index);
      }

      csv_ << std::fixed << std::setprecision(9)
           << (stamp - first_stamp_).seconds() << ','
           << message->frame_index << ',' << stamp.nanoseconds() << ','
           << message->source << ',' << message->image1_name << ','
           << message->image2_name << ',' << message->synchronization_error_sec << ',';
      writeVector(q_gello); writeVector(gripper); writeVector(q_robot);
      writeVector(pose); writeVector(twist); writeVector(wrench);
      csv_ << relative1.string() << ',' << relative2.string() << '\n';

      ++frame_count_;
      if (frame_count_ % static_cast<std::uint64_t>(flush_every_n_frames_) == 0) {
        csv_.flush();
      }
    } catch (const std::exception & exception) {
      RCLCPP_FATAL(get_logger(), "Data logging failed: %s", exception.what());
      rclcpp::shutdown();
    }
  }

  void writeVector(const std::vector<double> & values)
  {
    for (const double value : values) {
      csv_ << value << ',';
    }
  }

  std::string paddedIndex(std::uint64_t index) const
  {
    std::ostringstream stream;
    stream << std::setw(10) << std::setfill('0') << index;
    return stream.str();
  }

  void writeHeader()
  {
    csv_ << "time,frame_index,stamp_ns,camera_source,image1_name,image2_name,sync_error_sec,";
    for (std::size_t index = 0; index < DOF; ++index) {
      csv_ << "q_gello_" << index << ',';
    }
    csv_ << "gripper_gello,";
    for (std::size_t index = 0; index < DOF; ++index) {
      csv_ << "q_robot_" << index << ',';
    }
    csv_ << "ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,"
         << "ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,"
         << "fx,fy,fz,tx,ty,tz,image1_path,image2_path\n";
  }

  void writeMetadata() const
  {
    if (episode_directory_.empty()) {
      return;
    }
    std::ofstream metadata(episode_directory_ / "metadata.json");
    if (metadata.is_open()) {
      metadata << "{\n"
               << "  \"frames\": " << frame_count_ << ",\n"
               << "  \"time_origin\": \"first synchronized camera pair\",\n"
               << "  \"pose_format\": \"xyz+quaternion_xyzw\",\n"
               << "  \"twist_format\": \"linear_xyz+angular_xyz\"\n"
               << "}\n";
    }
  }

  std::string output_root_;
  std::string episode_name_;
  fs::path episode_directory_, image1_directory_, image2_directory_;
  double maximum_state_age_sec_{0.05};
  int jpeg_quality_{95}, flush_every_n_frames_{30}, maximum_buffer_samples_{2000};
  std::ofstream csv_;
  std::mutex data_mutex_;
  bool started_{false};
  rclcpp::Time first_stamp_{0, 0, RCL_ROS_TIME};
  std::uint64_t frame_count_{0};
  std::deque<TimedSample> gello_samples_, gripper_samples_, robot_samples_;
  std::deque<TimedSample> pose_samples_, twist_samples_, force_samples_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr pair_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr gello_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gripper_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr force_subscription_;
};
}  // namespace cam_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<cam_pkg::DataLoggerNode>());
  rclcpp::shutdown();
  return 0;
}
