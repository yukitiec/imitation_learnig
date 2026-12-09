#include <rclcpp/rclcpp.hpp>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include "cam_pkg/msg/synchronized_images.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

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
  {0, 0, 255},
  {0, 255, 0},
  {255, 0, 0},
  {0, 255, 255},
  {255, 0, 255},
  {255, 255, 0},
}};

cv::Mat toBgr(const sensor_msgs::msg::Image & message, const bool is_depth)
{
  cv::Mat image = cv_bridge::toCvCopy(message, message.encoding)->image;
  if (image.empty()) {
    throw std::runtime_error("Received an empty image");
  }

  if (is_depth) {
    cv::Mat valid_mask = image > 0;
    cv::Mat normalized;
    cv::Mat colored;
    double minimum = 0.0;
    double maximum = 0.0;

    if (cv::countNonZero(valid_mask) > 0) {
      cv::minMaxLoc(image, &minimum, &maximum, nullptr, nullptr, valid_mask);
    }

    if (maximum > minimum) {
      image.convertTo(
        normalized, CV_8U, 255.0 / (maximum - minimum),
        -minimum * 255.0 / (maximum - minimum));
    } else {
      normalized = cv::Mat::zeros(image.size(), CV_8U);
    }

    cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO);
    return colored;
  }

  cv::Mat output;
  switch (image.channels()) {
    case 1:
      cv::cvtColor(image, output, cv::COLOR_GRAY2BGR);
      break;
    case 3:
      output = image;
      break;
    case 4:
      cv::cvtColor(image, output, cv::COLOR_BGRA2BGR);
      break;
    default:
      throw std::runtime_error("Unsupported image channel count: " + std::to_string(image.channels()));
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

    if (video_path_.empty()) {
      throw std::invalid_argument("dashboard_video must not be empty");
    }
    if (fps_ <= 0) {
      throw std::invalid_argument("dashboard_fps must be greater than zero");
    }
    if (history_limit_ < 2) {
      throw std::invalid_argument("history_samples must be at least 2");
    }

    const auto state_qos = rclcpp::SensorDataQoS().keep_last(300);

    image_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", rclcpp::QoS(30).reliable(),
      [this](cam_pkg::msg::SynchronizedImages::ConstSharedPtr message) {
        render(*message);
      });

    robot_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", state_qos,
      [this](sensor_msgs::msg::JointState::ConstSharedPtr message) {
        if (message->position.size() < kDof) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Ignoring /q_robot sample with %zu positions; expected at least %zu",
            message->position.size(), kDof);
          return;
        }
        std::copy_n(message->position.cbegin(), kDof, robot_.begin());
        have_robot_ = true;
      });

    raw_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", rclcpp::QoS(10),
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        updateArray(message->data, raw_, have_raw_, "/learned_qdot_raw");
      });

    command_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", rclcpp::QoS(10),
      [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr message) {
        updateArray(message->data, command_, have_command_, "/robot_qdot_cmd");
      });

    RCLCPP_INFO(
      get_logger(), "Dashboard output: %s (%d FPS, %d history samples)",
      video_path_.c_str(), fps_, history_limit_);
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
    const std::vector<double> & values, JointArray & destination, bool & available,
    const char * topic_name)
  {
    if (values.size() < kDof) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Ignoring %s sample with %zu values; expected at least %zu",
        topic_name, values.size(), kDof);
      return;
    }
    std::copy_n(values.cbegin(), kDof, destination.begin());
    available = true;
  }

  void trim(std::deque<JointArray> & history) const
  {
    const auto limit = static_cast<std::size_t>(history_limit_);
    while (history.size() > limit) {
      history.pop_front();
    }
  }

  static int plotY(const double value, const double scale, const int center_y)
  {
    return center_y - cvRound(value * scale);
  }

  void plotSingle(
    cv::Mat & dashboard, const std::deque<JointArray> & history, const int top,
    const std::string & title, const double scale) const
  {
    cv::rectangle(
      dashboard, {0, top}, {kDashboardWidth - 1, top + kPlotHeight - 1},
      {25, 25, 25}, cv::FILLED);
    cv::putText(
      dashboard, title, {12, top + 25}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
      {255, 255, 255}, 2, cv::LINE_AA);

    if (history.size() < 2) {
      return;
    }

    const int center_y = top + kPlotHeight / 2;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
      for (std::size_t index = 1; index < history.size(); ++index) {
        const int x0 = static_cast<int>((index - 1) * (kDashboardWidth - 1) / (history.size() - 1));
        const int x1 = static_cast<int>(index * (kDashboardWidth - 1) / (history.size() - 1));
        cv::line(
          dashboard,
          {x0, plotY(history[index - 1][joint], scale, center_y)},
          {x1, plotY(history[index][joint], scale, center_y)},
          kJointColors[joint], 1, cv::LINE_AA);
      }
    }
  }

  void plotActions(cv::Mat & dashboard, const int top, const double scale) const
  {
    cv::rectangle(
      dashboard, {0, top}, {kDashboardWidth - 1, top + kPlotHeight - 1},
      {25, 25, 25}, cv::FILLED);
    cv::putText(
      dashboard, "ACT velocity: raw thin, commanded bold [rad/s]", {12, top + 25},
      cv::FONT_HERSHEY_SIMPLEX, 0.65, {255, 255, 255}, 2, cv::LINE_AA);

    const std::size_t count = std::min(raw_history_.size(), command_history_.size());
    if (count < 2) {
      return;
    }

    const int center_y = top + kPlotHeight / 2;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
      for (std::size_t index = 1; index < count; ++index) {
        const int x0 = static_cast<int>((index - 1) * (kDashboardWidth - 1) / (count - 1));
        const int x1 = static_cast<int>(index * (kDashboardWidth - 1) / (count - 1));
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

  void openWriter(const cv::Size & frame_size)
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
      static_cast<double>(fps_), frame_size, true);
    if (!writer_.isOpened()) {
      throw std::runtime_error("Cannot open dashboard video: " + video_path_);
    }
  }

  void render(const cam_pkg::msg::SynchronizedImages & message)
  {
    try {
      cv::Mat left = toBgr(message.image1, false);
      const bool second_is_depth =
        message.source == "realsense" && message.image2_name == "depth";
      cv::Mat right = toBgr(message.image2, second_is_depth);

      cv::resize(left, left, {kDashboardWidth / 2, kImageHeight});
      cv::resize(right, right, {kDashboardWidth / 2, kImageHeight});

      cv::Mat dashboard(kDashboardHeight, kDashboardWidth, CV_8UC3, cv::Scalar(0, 0, 0));
      left.copyTo(dashboard(cv::Rect(0, 0, kDashboardWidth / 2, kImageHeight)));
      right.copyTo(
        dashboard(cv::Rect(kDashboardWidth / 2, 0, kDashboardWidth / 2, kImageHeight)));

      if (have_robot_) {
        robot_history_.push_back(robot_);
      }
      if (have_raw_) {
        raw_history_.push_back(raw_);
      }
      if (have_command_) {
        command_history_.push_back(command_);
      }

      trim(robot_history_);
      trim(raw_history_);
      trim(command_history_);

      plotSingle(dashboard, robot_history_, kImageHeight, "UR joint angles [rad]", 25.0);
      plotActions(dashboard, kImageHeight + kPlotHeight, 120.0);

      openWriter(dashboard.size());
      writer_.write(dashboard);

      if (show_window_) {
        cv::imshow("ACT dashboard", dashboard);
        cv::waitKey(1);
      }
    } catch (const std::exception & exception) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "Dashboard rendering failed: %s", exception.what());
    }
  }

  std::string video_path_;
  int fps_{30};
  int history_limit_{300};
  bool show_window_{false};
  bool have_robot_{false};
  bool have_raw_{false};
  bool have_command_{false};

  cv::VideoWriter writer_;
  JointArray robot_{};
  JointArray raw_{};
  JointArray command_{};
  std::deque<JointArray> robot_history_;
  std::deque<JointArray> raw_history_;
  std::deque<JointArray> command_history_;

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
  rclcpp::shutdown();
  return 0;
}
