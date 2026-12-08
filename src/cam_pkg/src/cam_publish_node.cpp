#include "cam_pkg/cam_publish_node.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

CamPublishNode::CamPublishNode()
: Node("cam_publish_node")
{
  mode_ = declare_parameter<std::string>("camera_mode", "ximea");
  fps_ = declare_parameter<int>("capture_fps", 60);
  width_ = declare_parameter<int>("ximea.width", 1024);
  height_ = declare_parameter<int>("ximea.height", 1024);
  exposure_us_ = declare_parameter<int>("ximea.exposure_us", 14000);
  gain_ = declare_parameter<int>("ximea.gain", 20);
  binning_ = declare_parameter<bool>("ximea.binning", false);
  leader_serial_ = declare_parameter<std::string>("ximea.leader_serial", "30957651");
  follower_serial_ = declare_parameter<std::string>("ximea.follower_serial", "30958851");
  rs_rgb_topic_ = declare_parameter<std::string>(
    "realsense.rgb_topic", "/camera/camera/color/image_raw");
  rs_depth_topic_ = declare_parameter<std::string>(
    "realsense.depth_topic", "/camera/camera/depth/image_rect_raw");
  queue_size_ = declare_parameter<int>("sync_queue_size", 120);
  max_sync_error_sec_ = declare_parameter<double>("max_sync_error_sec", 0.012);

  if ((mode_ != "ximea" && mode_ != "realsense") || fps_ <= 0 ||
    width_ <= 0 || height_ <= 0 || exposure_us_ <= 0 || queue_size_ < 2 ||
    max_sync_error_sec_ <= 0.0)
  {
    throw std::invalid_argument("Invalid camera parameters");
  }

  pair_pub_ = create_publisher<cam_pkg::msg::SynchronizedImages>(
    "/camera/synchronized_images", rclcpp::QoS(queue_size_).reliable());

  if (mode_ == "ximea") {
    capture_thread_ = std::thread(&CamPublishNode::captureXimeaPair, this);
  } else {
    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(queue_size_);
    rgb_sub_.subscribe(this, rs_rgb_topic_, sensor_qos.get_rmw_qos_profile());
    depth_sub_.subscribe(this, rs_depth_topic_, sensor_qos.get_rmw_qos_profile());
    rs_sync_ = std::make_shared<message_filters::Synchronizer<Policy>>(
      Policy(static_cast<std::uint32_t>(queue_size_)), rgb_sub_, depth_sub_);
    rs_sync_->setMaxIntervalDuration(
      rclcpp::Duration::from_seconds(max_sync_error_sec_));
    rs_sync_->registerCallback(
      std::bind(
        &CamPublishNode::realsensePair, this,
        std::placeholders::_1, std::placeholders::_2));
  }

  RCLCPP_INFO(
    get_logger(), "Camera mode=%s, requested FPS=%d", mode_.c_str(), fps_);
}

CamPublishNode::~CamPublishNode()
{
  stop_.store(true);
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
}

sensor_msgs::msg::Image CamPublishNode::toMsg(
  const cv::Mat & image,
  const std::string & encoding,
  const rclcpp::Time & stamp,
  const std::string & frame_id)
{
  std_msgs::msg::Header header;
  header.stamp = stamp;
  header.frame_id = frame_id;
  return *cv_bridge::CvImage(header, encoding, image).toImageMsg();
}

void CamPublishNode::publishPair(
  const Image & image1,
  const Image & image2,
  const std::string & source,
  const std::string & image1_name,
  const std::string & image2_name,
  double synchronization_error_sec)
{
  cam_pkg::msg::SynchronizedImages message;
  const rclcpp::Time stamp1(image1.header.stamp);
  const rclcpp::Time stamp2(image2.header.stamp);
  message.header.stamp = stamp1 > stamp2 ? image1.header.stamp : image2.header.stamp;
  message.header.frame_id = source + "_image_pair";
  message.frame_index = frame_index_++;
  message.source = source;
  message.image1_name = image1_name;
  message.image2_name = image2_name;
  message.image1 = image1;
  message.image2 = image2;
  message.synchronization_error_sec = synchronization_error_sec;
  pair_pub_->publish(std::move(message));
}

void CamPublishNode::captureXimeaPair()
{
  try {
#if SYNC_CAMERAS
    std::array<Ximea, 2> cameras = {
      Ximea(
        static_cast<unsigned int>(width_), static_cast<unsigned int>(height_),
        static_cast<unsigned int>(fps_), leader_serial_,
        static_cast<unsigned int>(exposure_us_), binning_, false),
      Ximea(
        static_cast<unsigned int>(width_), static_cast<unsigned int>(height_),
        static_cast<unsigned int>(fps_), follower_serial_,
        static_cast<unsigned int>(exposure_us_), binning_, true)};
#else
    std::array<Ximea, 2> cameras = {
      Ximea(width_, height_, fps_, leader_serial_, exposure_us_, binning_, false),
      Ximea(width_, height_, fps_, follower_serial_, exposure_us_, binning_, false)};
#endif

    cameras[0].SetGain(gain_);
    cameras[1].SetGain(gain_);

    while (rclcpp::ok() && !stop_.load()) {
      cv::Mat left = cameras[0].GetNextImageOcvMat();
      cv::Mat right = cameras[1].GetNextImageOcvMat();
      if (left.empty() || right.empty()) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000, "Empty synchronized XIMEA pair");
        continue;
      }

      const rclcpp::Time stamp = now();
      const auto left_message = toMsg(
        left, left.channels() == 1 ? "mono8" : "bgr8", stamp, "ximea_left");
      const auto right_message = toMsg(
        right, right.channels() == 1 ? "mono8" : "bgr8", stamp, "ximea_right");
      publishPair(left_message, right_message, "ximea", "left", "right", 0.0);
    }
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(get_logger(), "XIMEA capture failed: %s", exception.what());
    stop_.store(true);
    rclcpp::shutdown();
  }
}

void CamPublishNode::realsensePair(
  const Image::ConstSharedPtr & rgb,
  const Image::ConstSharedPtr & depth)
{
  const double error = std::abs(
    (rclcpp::Time(rgb->header.stamp) - rclcpp::Time(depth->header.stamp)).seconds());
  if (error <= max_sync_error_sec_) {
    publishPair(*rgb, *depth, "realsense", "rgb", "depth", error);
  }
}

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<CamPublishNode>();
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
