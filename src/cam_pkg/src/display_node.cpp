#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include "cam_pkg/msg/synchronized_images.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace cam_pkg {
namespace {

constexpr size_t DOF = 6;
constexpr int W = 1280, IH = 360, PH = 250, H = IH + 2 * PH;
using A = std::array<double, DOF>;

cv::Mat bgr(const sensor_msgs::msg::Image &m, bool depth) {
  cv::Mat x = cv_bridge::toCvCopy(m, m.encoding)->image;
  if (x.empty())
    throw std::runtime_error("empty image");
  if (depth) {
    cv::Mat mask = x > 0, n, c;
    double lo = 0, hi = 0;
    cv::minMaxLoc(x, &lo, &hi, nullptr, nullptr, mask);
    if (hi > lo)
      x.convertTo(n, CV_8U, 255 / (hi - lo), -lo * 255 / (hi - lo));
    else
      n = cv::Mat::zeros(x.size(), CV_8U);
    cv::applyColorMap(n, c, cv::COLORMAP_TURBO);
    return c;
  }
  cv::Mat y;
  if (x.channels() == 1)
    cv::cvtColor(x, y, cv::COLOR_GRAY2BGR);
  else if (x.channels() == 3)
    y = x;
  else
    cv::cvtColor(x, y, cv::COLOR_BGRA2BGR);
  return y;
}

} // namespace

class DisplayNode final : public rclcpp::Node {
public:
  DisplayNode() : Node("display_node") {
    path_ = declare_parameter<std::string>("dashboard_video",
                                           "/workspace/outputs/dashboard.mp4");
    fps_ = declare_parameter<int>("dashboard_fps", 30);
    limit_ = declare_parameter<int>("history_samples", 300);
    show_ = declare_parameter<bool>("show_window", false);
    auto qos = rclcpp::SensorDataQoS().keep_last(300);
    imgs_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
        "/camera/synchronized_images", rclcpp::QoS(30).reliable(),
        [this](auto m) { render(*m); });
    robot_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/q_robot", qos, [this](auto m) {
          if (m->position.size() >= DOF) {
            std::copy_n(m->position.begin(), DOF, robot_.begin());
            have_robot_ = true;
          }
        });
    raw_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/learned_qdot_raw", 10, [this](auto m) {
          if (m->data.size() >= DOF) {
            std::copy_n(m->data.begin(), DOF, raw_.begin());
            have_raw_ = true;
          }
        });
    cmd_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/robot_qdot_cmd", 10, [this](auto m) {
          if (m->data.size() >= DOF) {
            std::copy_n(m->data.begin(), DOF, cmd_.begin());
            have_cmd_ = true;
          }
        });
  }

  ~DisplayNode() {
    if (writer_.isOpened())
      writer_.release();
    if (show_)
      cv::destroyAllWindows();
  }

private:
  void trim(std::deque<A> &q) {
    while (q.size() > static_cast<size_t>(limit_))
      q.pop_front();
  }

  void plotSingle(cv::Mat &d, const std::deque<A> &h, int top,
                  const std::string &t, double scale) {
    cv::rectangle(d, {0, top}, {W - 1, top + PH - 1}, {25, 25, 25},
                  cv::FILLED);
    cv::putText(d, t, {12, top + 25}, cv::FONT_HERSHEY_SIMPLEX, .65,
                {255, 255, 255}, 2, cv::LINE_AA);
    if (h.size() < 2)
      return;
    std::array<cv::Scalar, DOF> c = {
        {{0, 0, 255},
         {0, 255, 0},
         {255, 0, 0},
         {0, 255, 255},
         {255, 0, 255},
         {255, 255, 0}}};
    int cy = top + PH / 2;
    for (size_t j = 0; j < DOF; ++j)
      for (size_t i = 1; i < h.size(); ++i) {
        int x0 = (i - 1) * (W - 1) / (h.size() - 1),
            x1 = i * (W - 1) / (h.size() - 1);
        cv::line(d, {x0, cy - int(h[i - 1][j] * scale)},
                 {x1, cy - int(h[i][j] * scale)}, c[j], 1, cv::LINE_AA);
      }
  }

  void plotActions(cv::Mat &d, int top, double scale) {
    cv::rectangle(d, {0, top}, {W - 1, top + PH - 1}, {25, 25, 25},
                  cv::FILLED);
    cv::putText(d, "ACT velocity: raw dashed, commanded bold [rad/s]",
                {12, top + 25}, cv::FONT_HERSHEY_SIMPLEX, .65, {255, 255, 255},
                2, cv::LINE_AA);
    if (raw_h_.size() < 2 || cmd_h_.size() < 2)
      return;
    std::array<cv::Scalar, DOF> c = {
        {{0, 0, 255},
         {0, 255, 0},
         {255, 0, 0},
         {0, 255, 255},
         {255, 0, 255},
         {255, 255, 0}}};
    int cy = top + PH / 2;
    size_t n = std::min(raw_h_.size(), cmd_h_.size());
    for (size_t j = 0; j < DOF; ++j)
      for (size_t i = 1; i < n; ++i) {
        int x0 = (i - 1) * (W - 1) / (n - 1), x1 = i * (W - 1) / (n - 1);
        cv::line(d, {x0, cy - int(raw_h_[i - 1][j] * scale)},
                 {x1, cy - int(raw_h_[i][j] * scale)}, c[j], 1, cv::LINE_AA);
        cv::line(d, {x0, cy - int(cmd_h_[i - 1][j] * scale)},
                 {x1, cy - int(cmd_h_[i][j] * scale)}, c[j], 3, cv::LINE_AA);
      }
  }

  void render(const cam_pkg::msg::SynchronizedImages &m) {
    try {
      cv::Mat l = bgr(m.image1, false),
              r = bgr(m.image2,
                      m.source == "realsense" && m.image2_name == "depth");
      cv::resize(l, l, {640, IH});
      cv::resize(r, r, {640, IH});
      cv::Mat d(H, W, CV_8UC3, {0, 0, 0});
      l.copyTo(d({0, 0, 640, IH}));
      r.copyTo(d({640, 0, 640, IH}));
      if (have_robot_)
        robot_h_.push_back(robot_);
      if (have_raw_)
        raw_h_.push_back(raw_);
      if (have_cmd_)
        cmd_h_.push_back(cmd_);
      trim(robot_h_);
      trim(raw_h_);
      trim(cmd_h_);
      plotSingle(d, robot_h_, IH, "UR joint angles [rad]", 25);
      plotActions(d, IH + PH, 120);
      if (!writer_.isOpened()) {
        fs::path p(path_);
        if (!p.parent_path().empty())
          fs::create_directories(p.parent_path());
        writer_.open(path_, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps_,
                     d.size(), true);
        if (!writer_.isOpened())
          throw std::runtime_error("cannot open dashboard video");
      }
      writer_.write(d);
      if (show_) {
        cv::imshow("ACT dashboard", d);
        cv::waitKey(1);
      }
    } catch (const std::exception &e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "%s", e.what());
    }
  }

  std::string path_;
  int fps_{30}, limit_{300};
  bool show_{false}, have_robot_{false}, have_raw_{false}, have_cmd_{false};
  cv::VideoWriter writer_;
  A robot_{}, raw_{}, cmd_{};
  std::deque<A> robot_h_, raw_h_, cmd_h_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr imgs_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr raw_sub_,
      cmd_sub_;
};

} // namespace cam_pkg

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<cam_pkg::DisplayNode>());
  rclcpp::shutdown();
  return 0;
}
