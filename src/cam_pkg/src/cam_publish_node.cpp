#include "cam_pkg/cam_publish_node.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace
{
bool finitePositive(const double value)
{
  return std::isfinite(value) && value > 0.0;
}
}  // namespace

CamPublishNode::CamPublishNode()
: Node("cam_publish_node"),
  previous_report_time_(std::chrono::steady_clock::now())
{
  mode_ = declare_parameter<std::string>("camera_mode", "ximea");
  fps_ = declare_parameter<int>("capture_fps", 60);
  width_ = declare_parameter<int>("ximea.width", 1024);
  height_ = declare_parameter<int>("ximea.height", 1024);
  publish_width_ = declare_parameter<int>("publish_width", 512);
  publish_height_ = declare_parameter<int>("publish_height", 512);
  exposure_us_ = declare_parameter<int>("ximea.exposure_us", 14000);
  gain_ = declare_parameter<int>("ximea.gain", 20);
  binning_ = declare_parameter<bool>("ximea.binning", false);
  publish_mono8_ = declare_parameter<bool>("publish_mono8", true);
  leader_serial_ = declare_parameter<std::string>("ximea.leader_serial", "30957651");
  follower_serial_ = declare_parameter<std::string>("ximea.follower_serial", "30958851");
  rs_rgb_topic_ = declare_parameter<std::string>(
    "realsense.rgb_topic", "/camera/camera/color/image_raw");
  rs_depth_topic_ = declare_parameter<std::string>(
    "realsense.depth_topic", "/camera/camera/depth/image_rect_raw");
  sync_queue_size_ = declare_parameter<int>("sync_queue_size", 30);
  publish_queue_depth_ = declare_parameter<int>("publish_queue_depth", 2);
  pair_wait_timeout_ms_ = declare_parameter<int>("pair_wait_timeout_ms", 100);
  statistics_period_ms_ = declare_parameter<int>("statistics_period_ms", 5000);
  max_sync_error_sec_ = declare_parameter<double>("max_sync_error_sec", 0.012);

  if ((mode_ != "ximea" && mode_ != "realsense") || fps_ <= 0 ||
    width_ <= 0 || height_ <= 0 || publish_width_ <= 0 || publish_height_ <= 0 ||
    exposure_us_ <= 0 || sync_queue_size_ < 2 || publish_queue_depth_ < 1 ||
    pair_wait_timeout_ms_ < 1 || statistics_period_ms_ < 100 ||
    !finitePositive(max_sync_error_sec_))
  {
    throw std::invalid_argument("Invalid camera parameters");
  }
  if (exposure_us_ >= static_cast<int>(1.0e6 / static_cast<double>(fps_))) {
    RCLCPP_WARN(
      get_logger(),
      "Exposure %d us approaches/exceeds the %.1f us frame period at %d Hz",
      exposure_us_, 1.0e6 / static_cast<double>(fps_), fps_);
  }

  // Online images are freshness-sensitive. A best-effort, volatile, bounded
  // queue prevents a slow subscriber from forcing old multi-megabyte pairs to
  // accumulate behind the camera acquisition path.
  auto pair_qos = rclcpp::SensorDataQoS().keep_last(
    static_cast<std::size_t>(publish_queue_depth_));
  pair_pub_ = create_publisher<cam_pkg::msg::SynchronizedImages>(
    "/camera/synchronized_images", pair_qos);

  statistics_timer_ = create_wall_timer(
    std::chrono::milliseconds(statistics_period_ms_),
    std::bind(&CamPublishNode::reportRuntimeStatistics, this));

  if (mode_ == "ximea") {
    capture_thread_ = std::thread(&CamPublishNode::captureXimeaPair, this);
  } else {
    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(
      static_cast<std::size_t>(sync_queue_size_));
    rgb_sub_.subscribe(this, rs_rgb_topic_, sensor_qos.get_rmw_qos_profile());
    depth_sub_.subscribe(this, rs_depth_topic_, sensor_qos.get_rmw_qos_profile());
    rs_sync_ = std::make_shared<message_filters::Synchronizer<Policy>>(
      Policy(static_cast<std::uint32_t>(sync_queue_size_)), rgb_sub_, depth_sub_);
    rs_sync_->setMaxIntervalDuration(
      rclcpp::Duration::from_seconds(max_sync_error_sec_));
    rs_sync_->registerCallback(
      std::bind(
        &CamPublishNode::realsensePair, this,
        std::placeholders::_1, std::placeholders::_2));
  }

  RCLCPP_INFO(
    get_logger(),
    "Camera mode=%s requested=%d Hz capture=%dx%d publish=%dx%d "
    "best_effort_depth=%d max_pair_error=%.3f ms",
    mode_.c_str(), fps_, width_, height_, publish_width_, publish_height_,
    publish_queue_depth_, max_sync_error_sec_ * 1000.0);
}

CamPublishNode::~CamPublishNode()
{
  stop_.store(true);
  frame_condition_.notify_all();
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
}

sensor_msgs::msg::Image CamPublishNode::toMsg(
  const cv::Mat & image,
  const std::string & encoding,
  const rclcpp::Time & stamp,
  const std::string & frame_id) const
{
  std_msgs::msg::Header header;
  header.stamp = stamp;
  header.frame_id = frame_id;
  return *cv_bridge::CvImage(header, encoding, image).toImageMsg();
}

cv::Mat CamPublishNode::prepareForPublication(const cv::Mat & source) const
{
  if (source.empty()) {
    return {};
  }

  cv::Mat converted;
  if (publish_mono8_) {
    if (source.channels() == 1) {
      converted = source;
    } else if (source.channels() == 3) {
      cv::cvtColor(source, converted, cv::COLOR_BGR2GRAY);
    } else if (source.channels() == 4) {
      cv::cvtColor(source, converted, cv::COLOR_BGRA2GRAY);
    } else {
      throw std::runtime_error("Unsupported XIMEA channel count");
    }
  } else {
    if (source.channels() == 3) {
      converted = source;
    } else if (source.channels() == 1) {
      cv::cvtColor(source, converted, cv::COLOR_GRAY2BGR);
    } else if (source.channels() == 4) {
      cv::cvtColor(source, converted, cv::COLOR_BGRA2BGR);
    } else {
      throw std::runtime_error("Unsupported XIMEA channel count");
    }
  }

  if (converted.cols == publish_width_ && converted.rows == publish_height_) {
    return converted.clone();
  }
  cv::Mat resized;
  cv::resize(
    converted, resized, cv::Size(publish_width_, publish_height_),
    0.0, 0.0, cv::INTER_AREA);
  return resized;
}

void CamPublishNode::publishPair(
  const Image & image1,
  const Image & image2,
  const std::string & source,
  const std::string & image1_name,
  const std::string & image2_name,
  const double synchronization_error_sec)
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
  std::lock_guard<std::mutex> lock(counter_mutex_);
  ++counters_.published_pairs;
}

void CamPublishNode::recordWorkerFailure(std::exception_ptr failure)
{
  {
    std::lock_guard<std::mutex> lock(frame_mutex_);
    if (!worker_failure_) {
      worker_failure_ = std::move(failure);
    }
  }
  stop_.store(true);
  frame_condition_.notify_all();
}

void CamPublishNode::acquireXimea(
  Ximea & camera,
  FrameSlot & slot,
  const bool is_left)
{
  try {
    while (rclcpp::ok() && !stop_.load()) {
      cv::Mat image = camera.GetNextImageOcvMat();
      const rclcpp::Time capture_stamp = now();
      if (image.empty()) {
        std::lock_guard<std::mutex> counter_lock(counter_mutex_);
        ++counters_.empty_frames;
        continue;
      }

      // Clone here because the XIMEA wrapper may reuse its acquisition buffer
      // on the next xiGetImage call.
      cv::Mat owned = image.clone();
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        slot.image = std::move(owned);
        slot.stamp = capture_stamp;
        ++slot.sequence;
        slot.valid = true;
      }
      {
        std::lock_guard<std::mutex> counter_lock(counter_mutex_);
        if (is_left) {
          ++counters_.acquired_left;
        } else {
          ++counters_.acquired_right;
        }
      }
      frame_condition_.notify_one();
    }
  } catch (...) {
    recordWorkerFailure(std::current_exception());
  }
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

    std::thread left_worker(
      &CamPublishNode::acquireXimea, this,
      std::ref(cameras[0]), std::ref(left_slot_), true);
    std::thread right_worker(
      &CamPublishNode::acquireXimea, this,
      std::ref(cameras[1]), std::ref(right_slot_), false);

    std::uint64_t consumed_left = 0;
    std::uint64_t consumed_right = 0;

    while (rclcpp::ok() && !stop_.load()) {
      cv::Mat left;
      cv::Mat right;
      rclcpp::Time left_stamp(0, 0, get_clock()->get_clock_type());
      rclcpp::Time right_stamp(0, 0, get_clock()->get_clock_type());

      {
        std::unique_lock<std::mutex> lock(frame_mutex_);
        const bool ready = frame_condition_.wait_for(
          lock,
          std::chrono::milliseconds(pair_wait_timeout_ms_),
          [&]() {
            return stop_.load() || worker_failure_ ||
                   (left_slot_.valid && right_slot_.valid &&
                    left_slot_.sequence > consumed_left &&
                    right_slot_.sequence > consumed_right);
          });

        if (!ready) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Timed out waiting for a new XIMEA frame pair");
          continue;
        }
        if (stop_.load() || worker_failure_) {
          break;
        }

        const double sync_error = std::abs(
          (left_slot_.stamp - right_slot_.stamp).seconds());
        if (sync_error > max_sync_error_sec_) {
          // Consume only the older frame. The newer frame remains available to
          // pair with the next arrival from the lagging camera.
          if (left_slot_.stamp < right_slot_.stamp) {
            consumed_left = left_slot_.sequence;
          } else {
            consumed_right = right_slot_.sequence;
          }
          {
            std::lock_guard<std::mutex> counter_lock(counter_mutex_);
            ++counters_.dropped_for_sync;
          }
          continue;
        }

        left = left_slot_.image.clone();
        right = right_slot_.image.clone();
        left_stamp = left_slot_.stamp;
        right_stamp = right_slot_.stamp;
        consumed_left = left_slot_.sequence;
        consumed_right = right_slot_.sequence;
      }

      left = prepareForPublication(left);
      right = prepareForPublication(right);
      if (left.empty() || right.empty()) {
        continue;
      }
      const auto left_message = toMsg(
        left, publish_mono8_ ? "mono8" : "bgr8", left_stamp, "ximea_left");
      const auto right_message = toMsg(
        right, publish_mono8_ ? "mono8" : "bgr8", right_stamp, "ximea_right");
      publishPair(
        left_message, right_message, "ximea", "left", "right",
        std::abs((left_stamp - right_stamp).seconds()));
    }

    stop_.store(true);
    frame_condition_.notify_all();
    if (left_worker.joinable()) {
      left_worker.join();
    }
    if (right_worker.joinable()) {
      right_worker.join();
    }

    std::exception_ptr failure;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      failure = worker_failure_;
    }
    if (failure) {
      try {
        std::rethrow_exception(failure);
      } catch (const std::exception & exception) {
        RCLCPP_FATAL(get_logger(), "XIMEA worker failed: %s", exception.what());
      } catch (...) {
        RCLCPP_FATAL(get_logger(), "XIMEA worker failed with an unknown exception");
      }
    }
  } catch (const std::exception & exception) {
    stop_.store(true);
    frame_condition_.notify_all();
    RCLCPP_FATAL(get_logger(), "XIMEA setup/capture failed: %s", exception.what());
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
  } else {
    std::lock_guard<std::mutex> lock(counter_mutex_);
    ++counters_.dropped_for_sync;
  }
}

void CamPublishNode::reportRuntimeStatistics()
{
  RuntimeCounters current;
  RuntimeCounters previous;
  {
    std::lock_guard<std::mutex> lock(counter_mutex_);
    current = counters_;
    previous = previous_counters_;
    previous_counters_ = counters_;
  }
  const auto current_time = std::chrono::steady_clock::now();
  const double elapsed = std::chrono::duration<double>(
    current_time - previous_report_time_).count();
  previous_report_time_ = current_time;
  if (!finitePositive(elapsed)) {
    return;
  }

  const auto delta_left = current.acquired_left - previous.acquired_left;
  const auto delta_right = current.acquired_right - previous.acquired_right;
  const auto delta_pairs = current.published_pairs - previous.published_pairs;
  const auto delta_drops = current.dropped_for_sync - previous.dropped_for_sync;

  RCLCPP_INFO(
    get_logger(),
    "Camera rates: left=%.2f Hz right=%.2f Hz pairs=%.2f Hz "
    "sync_drops=%llu empty_total=%llu subscribers=%zu",
    static_cast<double>(delta_left) / elapsed,
    static_cast<double>(delta_right) / elapsed,
    static_cast<double>(delta_pairs) / elapsed,
    static_cast<unsigned long long>(delta_drops),
    static_cast<unsigned long long>(current.empty_frames),
    pair_pub_->get_subscription_count());
}

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<CamPublishNode>();
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception & exception) {
    std::fprintf(stderr, "cam_publish_node fatal error: %s\n", exception.what());
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return 0;
}
