#include <rclcpp/rclcpp.hpp>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "cam_pkg/msg/synchronized_images.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace cam_pkg
{
namespace
{
constexpr std::size_t kDof = 6;
constexpr int kDashboardWidth = 1280;
constexpr int kImageHeight = 360;
constexpr int kPlotHeight = 250;
constexpr int kDashboardHeight = kImageHeight + 2 * kPlotHeight;
using JointArray = std::array<double, kDof>;

const std::array<cv::Scalar, kDof> kJointColors{{
  {0, 0, 255}, {0, 255, 0}, {255, 0, 0},
  {0, 255, 255}, {255, 0, 255}, {255, 255, 0}}};

cv::Mat toBgr(const sensor_msgs::msg::Image & message, const bool is_depth)
{
  const cv::Mat input = cv_bridge::toCvCopy(message, message.encoding)->image;
  if (input.empty()) {
    throw std::runtime_error("Received an empty image");
  }
  if (is_depth) {
    cv::Mat valid = input > 0;
    cv::Mat normalized;
    double minimum = 0.0;
    double maximum = 0.0;
    if (cv::countNonZero(valid) > 0) {
      cv::minMaxLoc(input, &minimum, &maximum, nullptr, nullptr, valid);
    }
    if (maximum > minimum) {
      input.convertTo(
        normalized, CV_8U, 255.0 / (maximum - minimum),
        -minimum * 255.0 / (maximum - minimum));
    } else {
      normalized = cv::Mat::zeros(input.size(), CV_8U);
    }
    cv::Mat colored;
    cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO);
    return colored;
  }

  cv::Mat output;
  switch (input.channels()) {
    case 1:
      cv::cvtColor(input, output, cv::COLOR_GRAY2BGR);
      break;
    case 3:
      output = input.clone();
      break;
    case 4:
      cv::cvtColor(input, output, cv::COLOR_BGRA2BGR);
      break;
    default:
      throw std::runtime_error(
              "Unsupported image channel count: " + std::to_string(input.channels()));
  }
  return output;
}
}  // namespace

class DisplayNode final : public rclcpp::Node
{
public:
  DisplayNode()
  : Node("display_node")
  {
    video_path_ = declare_parameter<std::string>(
      "dashboard_video", "/workspace/outputs/dashboard.mp4");
    fps_ = declare_parameter<int>("dashboard_fps", 30);
    history_limit_ = declare_parameter<int>("history_samples", 300);
    show_window_ = declare_parameter<bool>("show_window", false);
    image_timeout_sec_ = declare_parameter<double>("image_timeout_sec", 0.5);

    if (video_path_.empty() || fps_ <= 0 || history_limit_ < 2 || image_timeout_sec_ <= 0.0) {
      throw std::invalid_argument("Invalid display-node parameters");
    }

    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(2);
    const auto state_qos = rclcpp::SensorDataQoS().keep_last(100);

    // Camera publisher is BEST_EFFORT SensorDataQoS. The subscription must not
    // request RELIABLE delivery. The callback stores only the latest pair;
    // rendering/video encoding happens on a bounded-rate timer.
    image_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", sensor_qos,
      [this](cam_pkg::msg::SynchronizedImages::ConstSharedPtr message) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        latest_images_ = std::move(message);
        latest_image_receive_ns_ = now().nanoseconds();
      });

    robot_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", state_qos,
      [this](sensor_msgs::msg::JointState::ConstSharedPtr message) {
        if (message->position.size() < kDof) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Ignoring /q_robot sample with %zu positions", message->position.size());
          return;
        }
        JointArray value{};
        std::copy_n(message->position.cbegin(), kDof, value.begin());
        std::lock_guard<std::mutex> lock(data_mutex_);
        robot_ = value;
        have_robot_ = true;
      });

    raw_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        updateArray(message->data, raw_, have_raw_, "/learned_qdot_raw");
      });
    command_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", state_qos,
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        updateArray(message->data, command_, have_command_, "/robot_qdot_cmd");
      });

    render_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / static_cast<double>(fps_))),
      std::bind(&DisplayNode::renderLatest, this));

    RCLCPP_INFO(
      get_logger(),
      "Dashboard output=%s rate=%d Hz camera_qos=BEST_EFFORT depth=2 window=%s",
      video_path_.c_str(), fps_, show_window_ ? "true" : "false");
  }

  ~DisplayNode() override
  {
    if (writer_.isOpened()) {
      writer_.release();
    }
    if (show_window_) {
      cv::destroyAllWindows();
    }
  }

private:
  void updateArray(
    const std::vector<double> & values, JointArray & destination,
    bool & available, const char * topic_name)
  {
    if (values.size() < kDof ||
      !std::all_of(values.cbegin(), values.cbegin() + kDof, [](double value) {
        return std::isfinite(value);
      }))
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Ignoring invalid %s sample", topic_name);
      return;
    }
    JointArray value{};
    std::copy_n(values.cbegin(), kDof, value.begin());
    std::lock_guard<std::mutex> lock(data_mutex_);
    destination = value;
    available = true;
  }

  void trim(std::deque<JointArray> & history) const
  {
    while (history.size() > static_cast<std::size_t>(history_limit_)) {
      history.pop_front();
    }
  }

  static int plotY(double value, double scale, int center_y)
  {
    return center_y - cvRound(value * scale);
  }

  void plotSingle(
    cv::Mat & dashboard, const std::deque<JointArray> & history,
    int top, const std::string & title, double scale) const
  {
    cv::rectangle(
      dashboard, {0, top}, {kDashboardWidth - 1, top + kPlotHeight - 1},
      {25, 25, 25}, cv::FILLED);
    cv::putText(
      dashboard, title, {12, top + 25}, cv::FONT_HERSHEY_SIMPLEX,
      0.65, {255, 255, 255}, 2, cv::LINE_AA);
    if (history.size() < 2) {
      return;
    }
    const int center_y = top + kPlotHeight / 2;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
      for (std::size_t index = 1; index < history.size(); ++index) {
        const int x0 = static_cast<int>(
          (index - 1) * (kDashboardWidth - 1) / (history.size() - 1));
        const int x1 = static_cast<int>(
          index * (kDashboardWidth - 1) / (history.size() - 1));
        cv::line(
          dashboard,
          {x0, plotY(history[index - 1][joint], scale, center_y)},
          {x1, plotY(history[index][joint], scale, center_y)},
          kJointColors[joint], 1, cv::LINE_AA);
      }
    }
  }

  void plotActions(cv::Mat & dashboard, int top, double scale) const
  {
    cv::rectangle(
      dashboard, {0, top}, {kDashboardWidth - 1, top + kPlotHeight - 1},
      {25, 25, 25}, cv::FILLED);
    cv::putText(
      dashboard, "Learned velocity: raw thin, commanded bold [rad/s]",
      {12, top + 25}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
      {255, 255, 255}, 2, cv::LINE_AA);
    const std::size_t count = std::min(raw_history_.size(), command_history_.size());
    if (count < 2) {
      return;
    }
    const int center_y = top + kPlotHeight / 2;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
      for (std::size_t index = 1; index < count; ++index) {
        const int x0 = static_cast<int>(
          (index - 1) * (kDashboardWidth - 1) / (count - 1));
        const int x1 = static_cast<int>(
          index * (kDashboardWidth - 1) / (count - 1));
        cv::line(
          dashboard,
          {x0, plotY(raw_history_[index - 1][joint], scale, center_y)},
          {x1, plotY(raw_history_[index][joint], scale, center_y)},
          kJointColors[joint], 1, cv::LINE_AA);
        cv::line(
          dashboard,
          {x0, plotY(command_history_[index - 1][joint], scale, center_y)},
          {x1, plotY(command_history_[index][joint], scale, center_y)},
          kJointColors[joint], 3, cv::LINE_AA);
      }
    }
  }

  void openWriter(const cv::Size & size)
  {
    if (writer_.isOpened()) {
      return;
    }
    const fs::path path(video_path_);
    if (!path.parent_path().empty()) {
      fs::create_directories(path.parent_path());
    }
    writer_.open(
      video_path_, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
      static_cast<double>(fps_), size, true);
    if (!writer_.isOpened()) {
      throw std::runtime_error("Cannot open dashboard video: " + video_path_);
    }
  }

  void renderLatest()
  {
    cam_pkg::msg::SynchronizedImages::ConstSharedPtr message;
    JointArray robot{};
    JointArray raw{};
    JointArray command{};
    bool have_robot = false;
    bool have_raw = false;
    bool have_command = false;
    std::int64_t receive_ns = 0;
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      message = latest_images_;
      receive_ns = latest_image_receive_ns_;
      robot = robot_;
      raw = raw_;
      command = command_;
      have_robot = have_robot_;
      have_raw = have_raw_;
      have_command = have_command_;
    }
    if (!message) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Waiting for synchronized images");
      return;
    }
    const double receive_age = static_cast<double>(now().nanoseconds() - receive_ns) * 1.0e-9;
    if (receive_age < 0.0 || receive_age > image_timeout_sec_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Latest dashboard image is stale: %.3f s", receive_age);
      return;
    }

    try {
      cv::Mat left = toBgr(message->image1, false);
      const bool second_is_depth =
        message->source == "realsense" && message->image2_name == "depth";
      cv::Mat right = toBgr(message->image2, second_is_depth);
      cv::resize(left, left, {kDashboardWidth / 2, kImageHeight});
      cv::resize(right, right, {kDashboardWidth / 2, kImageHeight});

      cv::Mat dashboard(
        kDashboardHeight, kDashboardWidth, CV_8UC3, cv::Scalar(0, 0, 0));
      left.copyTo(dashboard(cv::Rect(0, 0, kDashboardWidth / 2, kImageHeight)));
      right.copyTo(
        dashboard(cv::Rect(kDashboardWidth / 2, 0, kDashboardWidth / 2, kImageHeight)));

      if (have_robot) {
        robot_history_.push_back(robot);
      }
      if (have_raw) {
        raw_history_.push_back(raw);
      }
      if (have_command) {
        command_history_.push_back(command);
      }
      trim(robot_history_);
      trim(raw_history_);
      trim(command_history_);
      plotSingle(dashboard, robot_history_, kImageHeight, "UR joint angles [rad]", 25.0);
      plotActions(dashboard, kImageHeight + kPlotHeight, 120.0);
      openWriter(dashboard.size());
      writer_.write(dashboard);
      if (show_window_) {
        cv::imshow("Imitation dashboard", dashboard);
        cv::waitKey(1);
      }
    } catch (const std::exception & exception) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Dashboard rendering failed: %s", exception.what());
    }
  }

  std::string video_path_;
  int fps_{30};
  int history_limit_{300};
  bool show_window_{false};
  double image_timeout_sec_{0.5};

  std::mutex data_mutex_;
  cam_pkg::msg::SynchronizedImages::ConstSharedPtr latest_images_;
  std::int64_t latest_image_receive_ns_{0};
  bool have_robot_{false};
  bool have_raw_{false};
  bool have_command_{false};
  JointArray robot_{};
  JointArray raw_{};
  JointArray command_{};

  cv::VideoWriter writer_;
  std::deque<JointArray> robot_history_;
  std::deque<JointArray> raw_history_;
  std::deque<JointArray> command_history_;

  rclcpp::TimerBase::SharedPtr render_timer_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr image_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr raw_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr command_subscription_;
};
}  // namespace cam_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<cam_pkg::DisplayNode>());
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
