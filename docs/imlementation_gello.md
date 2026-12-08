Overall very good, but I have several concerns. Please fully implement or revise the code properly with meaningful comments.

## For `batting_ws` for collecting data using GELLO.
- please refactor `cam_pkg/src/data_logger_node.cpp` to properly save the data by iteratively writing data in a csv file whenever image is obtained. But, if it is not good for synchronization or guaranteeing the data quality, you don't need this.
- please refactor `cam_pkg/config/data_collection.yaml` please refactor this while maintaing comments. I guess I need to save all the data for collecting all information.

### `cam_pkg/src/data_logger_node.cpp` 
```cpp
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
```
### `cam_pkg/config/data_collection.yaml`
```yaml
# change
# episode_name: "episode_000000"
# dashboard_video: "/gello/datasets/episode_000000/dashboard.mp4"


cam_publish_node:
  ros__parameters:

    # Select one camera system:
    #   "ximea"     : synchronized left and right XIMEA cameras
    #   "realsense" : RGB and depth images from one RealSense camera
    #
    # XIMEA and RealSense are not used simultaneously.
    camera_mode: "ximea"  # ximea or realsense

    # Requested XIMEA frame rate.
    #
    # In RealSense mode, the RGB/depth profile is configured by
    # data_collection.launch.py.
    capture_fps: 60

    # Queue used for paired camera data.
    sync_queue_size: 120

    # Maximum permitted RGB-depth timestamp difference in RealSense mode.
    #
    # This parameter is not used to software-synchronize the two XIMEA
    # cameras. XIMEA synchronization uses the leader/follower arrangement.
    max_sync_error_sec: 0.012  # 0.012 s


    # Used only in ximea mode.
    ximea.width: 1024
    ximea.height: 1024
    ximea.exposure_us: 14000
    ximea.gain: 20  # maximum would be 20.
    ximea.binning: false  # downsample images.
    ximea.leader_serial: "30957651"
    ximea.follower_serial: "30958851"


    # Used only in realsense mode.
    realsense.rgb_topic: "/camera/camera/color/image_raw"
    realsense.depth_topic: "/camera/camera/depth/image_rect_raw"

data_logger_node:
  ros__parameters:

    output_root: /workspace/datasets/raw
    episode_name: episode_000001 # data_collection_episode name

    # Maximum permitted state-to-image timestamp difference.
    max_state_age_sec: 0.05
    # Maximum number of recent samples retained for every state stream.
    #
    # At 500 Hz, 2000 samples cover approximately four seconds.
    maximum_buffer_samples: 4000

    # RGB is saved with this JPEG quality.
    #
    # XIMEA images and RealSense depth images are saved as PNG.
    jpeg_quality: 95  # for rgb image. png for depth to maintain the integer

    # Flush data.csv after this many frames.
    flush_every_n_frames: 30
    png_compression: 2



display_node:
  ros__parameters:

    # change
    dashboard_video: /workspace/datasets/episode_000001/dashboard.mp4

    dashboard_fps: 30

    # At 20 dashboard FPS, 300 samples display approximately 15 seconds.
    history_samples: 300

    # Set false when running without X11 display access.
    show_window: true
```

## For `imitation_ws`
- I need `act_pkg/act_pkg/filter_node.py` to publish `/robot_qdot_cmd` when safety mechanism is not applied. This node will clip the `/learned_qdot_raw` within `maximum_joint_velocity` and `maximum_joint_acceleration` written in `act_pkg/config/deploy_act.yaml`. Additionally, smoothen using low pass filter with a cutoff frequency of 20 Hz using data in `act_pkg/config/deploy_act.yaml`

### `act_pkg/act_pkg/filter_node.py`
- publish `/robot_qdot_cmd` when safety mechanism is not applied. This node will clip the `/learned_qdot_raw` within `maximum_joint_velocity` and `maximum_joint_acceleration` written in `act_pkg/config/deploy_act.yaml`. Additionally, smoothen using low pass filter with a cutoff frequency of 20 Hz using data in `act_pkg/config/deploy_act.yaml`
- subscribe `/learned_qdot_raw`
### `act_pkg/config/deploy_act.yaml`
```yaml
act_inference_node:
  ros__parameters:
    checkpoints:
      - /workspace/outputs/act/batting_v1/seed_2/checkpoints/last/pretrained_model
    device: cuda
    inference_rate_hz: 20.0
    image_size: [512, 512]
    maximum_inference_age_sec: 0.10
    maximum_image_age_sec: 0.10
    maximum_state_age_sec: 0.05
    physically_disabled: true
    use_ee_pose: false
    use_ee_twist: false
    use_ft: false

  # Admissible joint velocity and acceleration.
  maximum_joint_velocity:
    - 0.25
    - 0.25
    - 0.25
    - 0.5
    - 0.5
    - 0.5

  maximum_joint_acceleration:
    - 0.5
    - 0.5
    - 0.5
    - 1.0
    - 1.0
    - 1.0

  action_lowpass_hz: 20.0  # cutoff frequency for the reconstructed action
```

### `cam_pkg/src/display_node.cpp`
- plot `/learned_qdot_raw` with dashed line, and `/robot_qdot_cmd` with bold line
```cpp
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <cam_pkg/msg/synchronized_images.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace cam_pkg {
namespace {
constexpr std::size_t DOF = 6;
constexpr int WIDTH = 1280, IMAGE_HEIGHT = 360, PLOT_HEIGHT = 250;
constexpr int HEIGHT = IMAGE_HEIGHT + 2 * PLOT_HEIGHT;
using JointArray = std::array<double, DOF>;

cv::Mat toBgr(const sensor_msgs::msg::Image & message, bool depth)
{
  cv::Mat image = cv_bridge::toCvCopy(message, message.encoding)->image;
  if (image.empty()) {throw std::runtime_error("empty image");}
  if (depth) {
    cv::Mat mask = image > 0, normalized, colored; double low = 0.0, high = 0.0;
    cv::minMaxLoc(image, &low, &high, nullptr, nullptr, mask);
    if (high > low) {image.convertTo(normalized, CV_8U, 255.0 / (high - low), -low * 255.0 / (high - low));}
    else {normalized = cv::Mat::zeros(image.size(), CV_8U);}
    cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO); return colored;
  }
  cv::Mat result;
  if (image.channels() == 1) {cv::cvtColor(image, result, cv::COLOR_GRAY2BGR);}
  else if (image.channels() == 3) {result = image;}
  else {cv::cvtColor(image, result, cv::COLOR_BGRA2BGR);}
  return result;
}
}  // namespace

class DisplayNode final : public rclcpp::Node
{
public:
  DisplayNode() : Node("display_node")
  {
    video_path_ = declare_parameter<std::string>("dashboard_video", "/workspace/outputs/dashboard.mp4");
    fps_ = declare_parameter<int>("dashboard_fps", 20);
    history_limit_ = static_cast<std::size_t>(declare_parameter<int>("history_samples", 300));
    show_window_ = declare_parameter<bool>("show_window", false);
    const auto qos = rclcpp::SensorDataQoS().keep_last(300);
    image_sub_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", rclcpp::QoS(30).reliable(),
      [this](cam_pkg::msg::SynchronizedImages::SharedPtr msg) {render(*msg);});
    robot_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", qos, [this](sensor_msgs::msg::JointState::SharedPtr msg) {
        if (msg->position.size() >= DOF) {std::copy_n(msg->position.begin(), DOF, robot_.begin()); have_robot_ = true;}
      });
    action_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() >= DOF) {std::copy_n(msg->data.begin(), DOF, action_.begin()); have_action_ = true;}
      });
    force_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", qos, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() >= DOF) {std::copy_n(msg->data.begin(), DOF, wrench_.begin()); have_wrench_ = true;}
      });
  }
  ~DisplayNode() override {if (writer_.isOpened()) {writer_.release();} if (show_window_) {cv::destroyAllWindows();}}

private:
  void draw(cv::Mat & canvas, const std::deque<JointArray> & history, int top,
    const std::string & title, double scale)
  {
    cv::rectangle(canvas, {0, top}, {WIDTH - 1, top + PLOT_HEIGHT - 1}, {25, 25, 25}, cv::FILLED);
    cv::putText(canvas, title, {12, top + 26}, cv::FONT_HERSHEY_SIMPLEX, 0.65, {255,255,255}, 2, cv::LINE_AA);
    const int center = top + PLOT_HEIGHT / 2;
    cv::line(canvas, {0, center}, {WIDTH - 1, center}, {90,90,90}, 1);
    if (history.size() < 2) {return;}
    const std::array<cv::Scalar, DOF> colors = {{{0,0,255},{0,255,0},{255,0,0},{0,255,255},{255,0,255},{255,255,0}}};
    for (std::size_t j = 0; j < DOF; ++j) {
      for (std::size_t i = 1; i < history.size(); ++i) {
        const int x0 = static_cast<int>((i - 1) * (WIDTH - 1) / (history.size() - 1));
        const int x1 = static_cast<int>(i * (WIDTH - 1) / (history.size() - 1));
        cv::line(canvas, {x0, center - static_cast<int>(history[i-1][j] * scale)},
          {x1, center - static_cast<int>(history[i][j] * scale)}, colors[j], 1, cv::LINE_AA);
      }
    }
  }

  void render(const cam_pkg::msg::SynchronizedImages & msg)
  {
    try {
      cv::Mat left = toBgr(msg.image1, false);
      cv::Mat right = toBgr(msg.image2, msg.source == "realsense" && msg.image2_name == "depth");
      cv::resize(left, left, {640, IMAGE_HEIGHT}); cv::resize(right, right, {640, IMAGE_HEIGHT});
      cv::Mat canvas(HEIGHT, WIDTH, CV_8UC3, {0,0,0});
      left.copyTo(canvas({0,0,640,IMAGE_HEIGHT})); right.copyTo(canvas({640,0,640,IMAGE_HEIGHT}));
      if (have_robot_) {robot_history_.push_back(robot_);}
      if (have_action_) {action_history_.push_back(action_);}
      while (robot_history_.size() > history_limit_) {robot_history_.pop_front();}
      while (action_history_.size() > history_limit_) {action_history_.pop_front();}
      draw(canvas, robot_history_, IMAGE_HEIGHT, "UR joint angles [rad]", 25.0);
      draw(canvas, action_history_, IMAGE_HEIGHT + PLOT_HEIGHT, "ACT raw joint velocity [rad/s]", 120.0);
      if (!writer_.isOpened()) {
        fs::path path(video_path_); fs::create_directories(path.parent_path());
        writer_.open(video_path_, cv::VideoWriter::fourcc('m','p','4','v'), fps_, canvas.size(), true);
        if (!writer_.isOpened()) {throw std::runtime_error("cannot open dashboard video");}
      }
      writer_.write(canvas);
      if (show_window_) {cv::imshow("ACT dashboard", canvas); cv::waitKey(1);}
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    }
  }

  std::string video_path_; int fps_{20}; std::size_t history_limit_{300}; bool show_window_{false};
  cv::VideoWriter writer_; JointArray robot_{}, action_{}, wrench_{};
  bool have_robot_{false}, have_action_{false}, have_wrench_{false};
  std::deque<JointArray> robot_history_, action_history_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr action_sub_, force_sub_;
};
}  // namespace cam_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv); rclcpp::spin(std::make_shared<cam_pkg::DisplayNode>()); rclcpp::shutdown(); return 0;
}

```

### Refactor `imitation_ws/src/cam_pkg/config/data_collection.yaml`
```yaml
# change
# episode_name: "episode_000000"
# dashboard_video: "/gello/datasets/episode_000000/dashboard.mp4"


cam_publish_node:
  ros__parameters:

    # Select one camera system:
    #   "ximea"     : synchronized left and right XIMEA cameras
    #   "realsense" : RGB and depth images from one RealSense camera
    #
    # XIMEA and RealSense are not used simultaneously.
    camera_mode: "ximea"  # ximea or realsense

    # Requested XIMEA frame rate.
    #
    # In RealSense mode, the RGB/depth profile is configured by
    # data_collection.launch.py.
    capture_fps: 60

    # Queue used for paired camera data.
    sync_queue_size: 120

    # Maximum permitted RGB-depth timestamp difference in RealSense mode.
    #
    # This parameter is not used to software-synchronize the two XIMEA
    # cameras. XIMEA synchronization uses the leader/follower arrangement.
    max_sync_error_sec: 0.012  # 0.012 s


    # Used only in ximea mode.
    ximea.width: 1024
    ximea.height: 1024
    ximea.exposure_us: 14000
    ximea.gain: 20  # maximum would be 20.
    ximea.binning: false  # downsample images.
    ximea.leader_serial: "30957651"
    ximea.follower_serial: "30958851"


    # Used only in realsense mode.
    realsense.rgb_topic: "/camera/camera/color/image_raw"
    realsense.depth_topic: "/camera/camera/depth/image_rect_raw"

data_logger_node:
  ros__parameters:
    output_root: /workspace/datasets/runtime_logs
    episode_name: act_test_000001

    # Maximum permitted state-to-image timestamp difference.
    max_state_age_sec: 0.050
    # Maximum number of recent samples retained for every state stream.
    #
    # At 60 Hz, 2000 samples cover approximately four seconds.
    maximum_buffer_samples: 4000

    # RGB is saved with this JPEG quality.
    #
    # XIMEA images and RealSense depth images are saved as PNG.
    jpeg_quality: 95  # for rgb image. png for depth to maintain the integer

    # Flush data.csv after this many frames.
    flush_every_n_frames: 30  # every 30 frames.
    png_compression: 2

    require_robot: true
    require_gello: false
    require_pose: false
    require_twist: false
    require_force: false


display_node:
  ros__parameters:

    # change
    dashboard_video: /workspace/datasets/runtime_logs/act_test_000001/dashboard.mp4

    dashboard_fps: 30

    # At 20 dashboard FPS, 300 samples display approximately 15 seconds.
    history_samples: 300

    # Set false when running without X11 display access.
    show_window: true
```

## `imitation_ws` shell script to launch the docker image
- `imitation_ws/run_imitation.sh` : run imitation docker image
```sh
#!/usr/bin/env bash
set -euo pipefail

#give x11 authority.
xhost +SI:localuser:root

cd ~/imitation_ws

python3 scripts/launch.py runtime
```
- `imitation_ws/start_imitation_tmux.sh`
	- run multi-window terminal
	- current version is copied from gello version. so modify for imitation_ws
```sh
#!/usr/bin/env bash
set -Eeuo pipefail

readonly SESSION="${GELLO_TMUX_SESSION:-gello}"
readonly WINDOW_NAME="imitation"
readonly CONTAINER_NAME="${GELLO_CONTAINER_NAME:-imitation_yuki}"
readonly HOST_WORKSPACE="${GELLO_HOST_WORKSPACE:-${HOME}/imitation_ws}"
readonly RUN_SCRIPT="${HOST_WORKSPACE}/run_imitation.sh"
readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly WORKSPACE_SETUP="/gello/ros2_ws/install/setup.bash"
readonly CONTAINER_TIMEOUT_SEC="${GELLO_CONTAINER_TIMEOUT_SEC:-60}"

log() {
  printf '[start-gello-tmux] %s\n' "$*"
}

fail() {
  printf '[start-gello-tmux] ERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

require_command tmux
require_command docker
[[ -x "${RUN_SCRIPT}" ]] || fail "Launch script is missing or not executable: ${RUN_SCRIPT}"
[[ "${CONTAINER_TIMEOUT_SEC}" =~ ^[0-9]+$ ]] || fail "GELLO_CONTAINER_TIMEOUT_SEC must be an integer"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  log "Removing existing tmux session: ${SESSION}"
  tmux kill-session -t "${SESSION}"
fi

# A detached tmux session otherwise starts with a small default geometry,
# commonly 80x24. Six panes cannot always be created within that geometry,
# which causes: "no space for new pane".
# Give the detached window a large virtual size before splitting it.
tmux new-session \
  -d \
  -x 240 \
  -y 60 \
  -s "${SESSION}" \
  -n "${WINDOW_NAME}"

readonly WINDOW_TARGET="${SESSION}:${WINDOW_NAME}"

# Capture stable tmux pane IDs. Pane indices can be renumbered after splits,
# whereas IDs such as %0 and %1 remain stable for the life of each pane.
PANE_DOCKER="$(tmux display-message -p -t "${WINDOW_TARGET}.0" '#{pane_id}')"
PANE_UR="$(tmux split-window -h -p 50 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"

# Split each column into three equal-height rows:
# first 1/3 + 2/3, then divide the 2/3 pane in half.
PANE_GELLO="$(tmux split-window -v -p 67 -t "${PANE_DOCKER}" -P -F '#{pane_id}')"
PANE_SERVICES="$(tmux split-window -v -p 50 -t "${PANE_GELLO}" -P -F '#{pane_id}')"

PANE_SAFETY="$(tmux split-window -v -p 67 -t "${PANE_UR}" -P -F '#{pane_id}')"
PANE_CAMERA="$(tmux split-window -v -p 50 -t "${PANE_SAFETY}" -P -F '#{pane_id}')"

# Keep accidental broadcast typing disabled.
tmux set-window-option -t "${WINDOW_TARGET}" synchronize-panes off

# Show stable role labels on pane borders.
tmux set-option -t "${SESSION}" pane-border-status top
tmux set-option -t "${SESSION}" pane-border-format ' #{pane_index}: #{pane_title} '

tmux select-pane -t "${PANE_DOCKER}" -T "Docker container"
tmux select-pane -t "${PANE_UR}" -T "UR driver"
tmux select-pane -t "${PANE_GELLO}" -T "GELLO publisher"
tmux select-pane -t "${PANE_SAFETY}" -T "Safety controller"
tmux select-pane -t "${PANE_SERVICES}" -T "Services / monitoring"
tmux select-pane -t "${PANE_CAMERA}" -T "Camera / logger"

# Pane 0 owns the interactive docker run command.
tmux send-keys \
  -t "${PANE_DOCKER}" \
  "cd '${HOST_WORKSPACE}' && exec '${RUN_SCRIPT}'" \
  C-m

# Prepare a shell-safe command for all panes that enter the running container.
# ROS-generated setup files can reference unset variables, so nounset is
# disabled while they are sourced.
read -r -d '' CONTAINER_COMMAND <<EOF || true
set -eo pipefail

echo "Waiting for Docker container: ${CONTAINER_NAME}"
deadline=\$((SECONDS + ${CONTAINER_TIMEOUT_SEC}))

until [[ "\$(docker inspect --format '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || true)" == "true" ]]; do
  if (( SECONDS >= deadline )); then
    echo "Error: timed out after ${CONTAINER_TIMEOUT_SEC}s waiting for ${CONTAINER_NAME}" >&2
    exec bash
  fi
  sleep 1
done

echo "Entering ${CONTAINER_NAME}..."
exec docker exec -it '${CONTAINER_NAME}' bash -lc '
  set -eo pipefail
  set +u
  source "${ROS_SETUP}"
  if [[ -f "${WORKSPACE_SETUP}" ]]; then
    source "${WORKSPACE_SETUP}"
  else
    echo "Warning: ROS workspace setup is missing: ${WORKSPACE_SETUP}" >&2
  fi
  set -u
  cd /gello
  exec bash
'
EOF

for pane_id in \
  "${PANE_UR}" \
  "${PANE_GELLO}" \
  "${PANE_SAFETY}" \
  "${PANE_SERVICES}" \
  "${PANE_CAMERA}"
do
  tmux send-keys -t "${pane_id}" "${CONTAINER_COMMAND}" C-m
done

# Select the UR-driver pane as the initial working pane.
tmux select-pane -t "${PANE_UR}"

log "Created a 2-column x 3-row tmux workspace in session '${SESSION}'."
log "Attach later with: tmux attach-session -t ${SESSION}"
exec tmux attach-session -t "${SESSION}"

```