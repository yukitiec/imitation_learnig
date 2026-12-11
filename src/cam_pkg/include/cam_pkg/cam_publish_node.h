#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "cam_pkg/msg/synchronized_images.hpp"
#include "cam_pkg/ximea/ximea.h"

class CamPublishNode final : public rclcpp::Node
{
public:
  CamPublishNode();
  ~CamPublishNode() override;

private:
  using Image = sensor_msgs::msg::Image;
  using Policy = message_filters::sync_policies::ApproximateTime<Image, Image>;

  struct FrameSlot
  {
    cv::Mat image;
    rclcpp::Time stamp{0, 0, RCL_SYSTEM_TIME};
    std::uint64_t sequence{0};
    bool valid{false};
  };

  struct RuntimeCounters
  {
    std::uint64_t acquired_left{0};
    std::uint64_t acquired_right{0};
    std::uint64_t published_pairs{0};
    std::uint64_t dropped_for_sync{0};
    std::uint64_t empty_frames{0};
  };

  sensor_msgs::msg::Image toMsg(
    const cv::Mat & image,
    const std::string & encoding,
    const rclcpp::Time & stamp,
    const std::string & frame_id) const;

  void publishPair(
    const Image & image1,
    const Image & image2,
    const std::string & source,
    const std::string & image1_name,
    const std::string & image2_name,
    double synchronization_error_sec);

  void captureXimeaPair();
  void acquireXimea(
    Ximea & camera,
    FrameSlot & slot,
    bool is_left);
  void realsensePair(
    const Image::ConstSharedPtr & rgb,
    const Image::ConstSharedPtr & depth);
  cv::Mat prepareForPublication(const cv::Mat & source) const;
  void reportRuntimeStatistics();
  void recordWorkerFailure(std::exception_ptr failure);

  std::string mode_;
  std::string leader_serial_;
  std::string follower_serial_;
  std::string rs_rgb_topic_;
  std::string rs_depth_topic_;

  int width_{1024};
  int height_{1024};
  int publish_width_{512};
  int publish_height_{512};
  int fps_{60};
  int exposure_us_{14000};
  int gain_{20};
  int sync_queue_size_{30};
  int publish_queue_depth_{2};
  int pair_wait_timeout_ms_{100};
  int statistics_period_ms_{5000};

  bool binning_{false};
  bool publish_mono8_{true};
  double max_sync_error_sec_{0.012};

  std::atomic<bool> stop_{false};
  std::thread capture_thread_;
  std::uint64_t frame_index_{0};

  mutable std::mutex frame_mutex_;
  std::condition_variable frame_condition_;
  FrameSlot left_slot_;
  FrameSlot right_slot_;
  std::exception_ptr worker_failure_;

  mutable std::mutex counter_mutex_;
  RuntimeCounters counters_;
  RuntimeCounters previous_counters_;
  std::chrono::steady_clock::time_point previous_report_time_;

  rclcpp::Publisher<cam_pkg::msg::SynchronizedImages>::SharedPtr pair_pub_;
  rclcpp::TimerBase::SharedPtr statistics_timer_;

  message_filters::Subscriber<Image> rgb_sub_;
  message_filters::Subscriber<Image> depth_sub_;
  std::shared_ptr<message_filters::Synchronizer<Policy>> rs_sync_;
};
