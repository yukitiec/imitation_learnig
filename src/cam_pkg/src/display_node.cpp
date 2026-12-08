#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <memory>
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
constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;
constexpr int DASHBOARD_WIDTH = 1280;
constexpr int IMAGE_HEIGHT = 360;
constexpr int PLOT_HEIGHT = 250;
constexpr int DASHBOARD_HEIGHT = IMAGE_HEIGHT + 2 * PLOT_HEIGHT;

double wrapToPi(double value)
{
  return std::remainder(value, TWO_PI);
}

cv::Mat toBgrForDisplay(const sensor_msgs::msg::Image & message, bool depth_image)
{
  cv::Mat image = cv_bridge::toCvCopy(message, message.encoding)->image;
  if (image.empty()) {
    throw std::runtime_error("Received an empty image");
  }

  if (depth_image) {
    cv::Mat valid_mask = image > 0;
    double minimum = 0.0;
    double maximum = 0.0;
    cv::minMaxLoc(image, &minimum, &maximum, nullptr, nullptr, valid_mask);

    cv::Mat normalized;
    if (maximum > minimum) {
      image.convertTo(
        normalized, CV_8U, 255.0 / (maximum - minimum),
        -minimum * 255.0 / (maximum - minimum));
    } else {
      normalized = cv::Mat::zeros(image.size(), CV_8U);
    }

    cv::Mat colored;
    cv::applyColorMap(normalized, colored, cv::COLORMAP_TURBO);
    colored.setTo(cv::Scalar(0, 0, 0), ~valid_mask);
    return colored;
  }

  cv::Mat output;
  if (image.channels() == 1) {
    cv::cvtColor(image, output, cv::COLOR_GRAY2BGR);
  } else if (image.channels() == 3) {
    output = image;
  } else if (image.channels() == 4) {
    cv::cvtColor(image, output, cv::COLOR_BGRA2BGR);
  } else {
    throw std::runtime_error("Unsupported image channel count");
  }
  return output;
}
}  // namespace

class DisplayNode : public rclcpp::Node
{
public:
  DisplayNode()
  : Node("display_node")
  {
    dashboard_video_path_ = declare_parameter<std::string>(
      "dashboard_video", "/gello/datasets/episode_000000/dashboard.mp4");
    dashboard_fps_ = declare_parameter<int>("dashboard_fps", 20);
    const int history_samples = declare_parameter<int>("history_samples", 300);
    show_window_ = declare_parameter<bool>("show_window", true);

    if (dashboard_fps_ <= 0 || history_samples < 2) {
      throw std::invalid_argument("dashboard_fps must be positive and history_samples >= 2");
    }
    history_samples_ = static_cast<std::size_t>(history_samples);

    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(300);

    pair_subscription_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images",
      rclcpp::QoS(30).reliable(),
      [this](const cam_pkg::msg::SynchronizedImages::SharedPtr message) {
        imagePairCallback(message);
      });

    gello_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/q_gello", sensor_qos,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        gello_joints_ = message->data;
      });

    robot_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", sensor_qos,
      [this](const sensor_msgs::msg::JointState::SharedPtr message) {
        robot_joints_ = message->position;
      });

    force_subscription_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", sensor_qos,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr message) {
        force_torque_ = message->data;
      });
  }

  ~DisplayNode() override
  {
    if (video_writer_.isOpened()) {
      video_writer_.release();
    }
    if (show_window_) {
      cv::destroyAllWindows();
    }
  }

private:
  void drawPlot(
    cv::Mat & dashboard,
    const std::deque<std::array<double, DOF>> & history,
    int top,
    const std::string & title,
    double pixels_per_unit,
    const std::string & unit)
  {
    cv::rectangle(
      dashboard, cv::Point(0, top),
      cv::Point(DASHBOARD_WIDTH - 1, top + PLOT_HEIGHT - 1),
      cv::Scalar(25, 25, 25), cv::FILLED);

    cv::putText(
      dashboard, title + " [" + unit + "]", cv::Point(12, top + 23),
      cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1,
      cv::LINE_AA);

    const int center_y = top + PLOT_HEIGHT / 2;
    cv::line(
      dashboard, cv::Point(0, center_y),
      cv::Point(DASHBOARD_WIDTH - 1, center_y), cv::Scalar(90, 90, 90), 1);

    if (history.size() < 2) {
      return;
    }

    const std::array<cv::Scalar, DOF> colors = {
      cv::Scalar(0, 0, 255), cv::Scalar(0, 255, 0),
      cv::Scalar(255, 0, 0), cv::Scalar(0, 255, 255),
      cv::Scalar(255, 0, 255), cv::Scalar(255, 255, 0)};

    for (std::size_t joint = 0; joint < DOF; ++joint) {
      for (std::size_t index = 1; index < history.size(); ++index) {
        const int x_previous = static_cast<int>(
          (index - 1) * static_cast<std::size_t>(DASHBOARD_WIDTH - 1) /
          (history.size() - 1));
        const int x_current = static_cast<int>(
          index * static_cast<std::size_t>(DASHBOARD_WIDTH - 1) /
          (history.size() - 1));
        const int y_previous = center_y - static_cast<int>(
          history[index - 1][joint] * pixels_per_unit);
        const int y_current = center_y - static_cast<int>(
          history[index][joint] * pixels_per_unit);
        cv::line(
          dashboard, cv::Point(x_previous, y_previous),
          cv::Point(x_current, y_current), colors[joint], 1, cv::LINE_AA);
      }
    }
  }

  void imagePairCallback(
    const cam_pkg::msg::SynchronizedImages::SharedPtr message)
  {
    try {
      const bool second_is_depth =
        message->source == "realsense" && message->image2_name == "depth";

      cv::Mat image1 = toBgrForDisplay(message->image1, false);
      cv::Mat image2 = toBgrForDisplay(message->image2, second_is_depth);
      cv::resize(image1, image1, cv::Size(640, IMAGE_HEIGHT));
      cv::resize(image2, image2, cv::Size(640, IMAGE_HEIGHT));

      cv::Mat dashboard(
        DASHBOARD_HEIGHT, DASHBOARD_WIDTH, CV_8UC3, cv::Scalar(0, 0, 0));
      image1.copyTo(dashboard(cv::Rect(0, 0, 640, IMAGE_HEIGHT)));
      image2.copyTo(dashboard(cv::Rect(640, 0, 640, IMAGE_HEIGHT)));

      const std::string image_title =
        message->source + ": " + message->image1_name + " | " +
        message->image2_name;
      cv::putText(
        dashboard, image_title, cv::Point(10, IMAGE_HEIGHT - 15),
        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1,
        cv::LINE_AA);

      if (gello_joints_.size() >= DOF && robot_joints_.size() >= DOF) {
        std::array<double, DOF> errors{};
        for (std::size_t index = 0; index < DOF; ++index) {
          errors[index] = wrapToPi(gello_joints_[index] - robot_joints_[index]);
        }
        joint_error_history_.push_back(errors);
      }

      if (force_torque_.size() >= DOF) {
        std::array<double, DOF> wrench{};
        std::copy_n(force_torque_.begin(), DOF, wrench.begin());
        wrench_history_.push_back(wrench);
      }

      while (joint_error_history_.size() > history_samples_) {
        joint_error_history_.pop_front();
      }
      while (wrench_history_.size() > history_samples_) {
        wrench_history_.pop_front();
      }

      drawPlot(
        dashboard, joint_error_history_, IMAGE_HEIGHT,
        "Wrapped GELLO - UR joint error", 45.0, "rad");
      drawPlot(
        dashboard, wrench_history_, IMAGE_HEIGHT + PLOT_HEIGHT,
        "UR force / torque", 8.0, "N / N m");

      if (!video_writer_.isOpened()) {
        const fs::path path(dashboard_video_path_);
        if (!path.parent_path().empty()) {
          fs::create_directories(path.parent_path());
        }
        video_writer_.open(
          dashboard_video_path_, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
          static_cast<double>(dashboard_fps_), dashboard.size(), true);
        if (!video_writer_.isOpened()) {
          throw std::runtime_error("Could not open dashboard video: " + dashboard_video_path_);
        }
      }

      video_writer_.write(dashboard);
      if (show_window_) {
        cv::imshow("Data collection dashboard", dashboard);
        cv::waitKey(1);
      }
    } catch (const std::exception & exception) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Dashboard update failed: %s", exception.what());
    }
  }

  std::string dashboard_video_path_;
  int dashboard_fps_{20};
  std::size_t history_samples_{300};
  bool show_window_{true};
  cv::VideoWriter video_writer_;
  std::vector<double> gello_joints_;
  std::vector<double> robot_joints_;
  std::vector<double> force_torque_;
  std::deque<std::array<double, DOF>> joint_error_history_;
  std::deque<std::array<double, DOF>> wrench_history_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr pair_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr gello_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_subscription_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr force_subscription_;
};
}  // namespace cam_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<cam_pkg::DisplayNode>());
  rclcpp::shutdown();
  return 0;
}
