## `cam_display_node.cpp`
```cpp
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "cam_pkg/msg/rgb_depth.hpp"

namespace fs = std::filesystem;
using namespace std::chrono_literals;

class CamDisplayNode : public rclcpp::Node
{
public:
  CamDisplayNode()
  : Node("cam_display_node"),
    left_frame_count_(0),
    right_frame_count_(0)
  {
    // Base output directory. You can change this as needed.
    output_root_ = fs::path("/home/yuki/hrc_rope_turning/video/cam_output");
    image_root_ = output_root_ / "images";
    video_root_ = output_root_ / "videos";
    left_image_dir_ = image_root_ / "left";
    right_image_dir_ = image_root_ / "right";

    // Create directories up front so callbacks can save immediately.
    createDirectories();

    // Save a session start time so each run creates unique video filenames.
    session_tag_ = makeTimestampString();

    // Track last display time so imshow is throttled to about 1 FPS.
    last_img_l_show_time_ = this->now();
    last_img_r_show_time_ = this->now();
    last_rgb_depth_show_time_ = this->now();

    sub_img_l_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/imgL", 10,
      std::bind(&CamDisplayNode::imgLCallback, this, std::placeholders::_1));

    sub_img_r_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/imgR", 10,
      std::bind(&CamDisplayNode::imgRCallback, this, std::placeholders::_1));

    sub_rgb_depth_ = this->create_subscription<cam_pkg::msg::RgbDepth>(
      "/rgb_depth", 10,
      std::bind(&CamDisplayNode::rgbDepthCallback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "CamDisplayNode started. Saving images under: %s", image_root_.string().c_str());
  }

  ~CamDisplayNode() override
  {
    try {
      RCLCPP_INFO(this->get_logger(), "Node destruction started. Creating videos from saved images...");

      // Release OpenCV GUI windows first.
      cv::destroyAllWindows();

      // Create videos from all saved images.
      bool left_ok = createVideoFromImages(left_image_dir_, video_root_ / ("left_" + session_tag_ + ".mp4"), "left");
      bool right_ok = createVideoFromImages(right_image_dir_, video_root_ / ("right_" + session_tag_ + ".mp4"), "right");

      // Delete the image directory only after video creation succeeds for both streams.
      /*if (left_ok && right_ok) {
        if (fs::exists(image_root_)) {
          fs::remove_all(image_root_);
          RCLCPP_INFO(this->get_logger(), "Deleted image directory: %s", image_root_.string().c_str());
        }
      } else {
        RCLCPP_WARN(this->get_logger(), "Image directory was not deleted because one or more videos could not be created.");
      }
	  */
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "Destructor error: %s", e.what());
    }
  }

private:
  void createDirectories()
  {
    try {
      fs::create_directories(left_image_dir_);
      fs::create_directories(right_image_dir_);
      fs::create_directories(video_root_);
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "Failed to create output directories: %s", e.what());
      throw;
    }
  }

  std::string makeTimestampString() const
  {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};

#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
  }

  std::string makeImageFilename(uint64_t frame_index, const rclcpp::Time & stamp) const
  {
    // Include both a frame counter and ROS timestamp in the filename.
    // The frame counter preserves arrival order even if timestamps repeat.
    std::ostringstream oss;
    oss << std::setw(10) << std::setfill('0') << frame_index
        << ".png";
    return oss.str();
  }

  bool shouldDisplay(rclcpp::Time & last_show_time)
  {
    // Throttle GUI display to roughly 1 frame per second.
    rclcpp::Time now_time = this->now();
    if ((now_time - last_show_time).seconds() >= 1.0) {
      last_show_time = now_time;
      return true;
    }
    return false;
  }

  void saveImage(const cv::Mat & img, const fs::path & dir, uint64_t frame_index, const rclcpp::Time & stamp, const std::string & tag)
  {
    try {
      const fs::path file_path = dir / makeImageFilename(frame_index, stamp);
      if (!cv::imwrite(file_path.string(), img)) {
        RCLCPP_ERROR(this->get_logger(), "Failed to save %s image: %s", tag.c_str(), file_path.string().c_str());
      }
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "Exception while saving %s image: %s", tag.c_str(), e.what());
    }
  }

  bool createVideoFromImages(const fs::path & image_dir, const fs::path & video_path, const std::string & tag)
  {
    try {
      if (!fs::exists(image_dir) || !fs::is_directory(image_dir)) {
        RCLCPP_WARN(this->get_logger(), "Image directory does not exist for %s: %s", tag.c_str(), image_dir.string().c_str());
        return false;
      }

      std::vector<fs::path> image_files;
      for (const auto & entry : fs::directory_iterator(image_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".png") {
          image_files.push_back(entry.path());
        }
      }

      if (image_files.empty()) {
        RCLCPP_WARN(this->get_logger(), "No images found for %s video creation in: %s", tag.c_str(), image_dir.string().c_str());
        return false;
      }

      // Sort filenames lexicographically.
      // Because we use zero-padded frame indices, this preserves the original order.
      std::sort(image_files.begin(), image_files.end());

      cv::Mat first_frame = cv::imread(image_files.front().string(), cv::IMREAD_UNCHANGED);
      if (first_frame.empty()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to read first image for %s video: %s", tag.c_str(), image_files.front().string().c_str());
        return false;
      }

      // Ensure video frames are compatible with VideoWriter.
      cv::Mat first_bgr;
      if (first_frame.channels() == 1) {
        cv::cvtColor(first_frame, first_bgr, cv::COLOR_GRAY2BGR);
      } else if (first_frame.channels() == 3) {
        first_bgr = first_frame;
      } else if (first_frame.channels() == 4) {
        cv::cvtColor(first_frame, first_bgr, cv::COLOR_BGRA2BGR);
      } else {
        RCLCPP_ERROR(this->get_logger(), "Unsupported channel count in first %s frame: %d", tag.c_str(), first_frame.channels());
        return false;
      }

      // Video FPS choice:
      // We do not skip any saved images, so every image becomes one video frame.
      // If you want playback close to real-time capture speed, adjust this FPS.
      // For very high-rate recordings, a large FPS may not be playable in all tools.
      const double video_fps = 30.0;

      const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
      cv::VideoWriter writer(video_path.string(), fourcc, video_fps, first_bgr.size(), true);
      if (!writer.isOpened()) {
        RCLCPP_ERROR(this->get_logger(), "Failed to open VideoWriter for %s: %s", tag.c_str(), video_path.string().c_str());
        return false;
      }

      for (const auto & image_file : image_files) {
        cv::Mat frame = cv::imread(image_file.string(), cv::IMREAD_UNCHANGED);
        if (frame.empty()) {
          RCLCPP_WARN(this->get_logger(), "Skipping unreadable %s frame: %s", tag.c_str(), image_file.string().c_str());
          continue;
        }

        cv::Mat frame_bgr;
        if (frame.channels() == 1) {
          cv::cvtColor(frame, frame_bgr, cv::COLOR_GRAY2BGR);
        } else if (frame.channels() == 3) {
          frame_bgr = frame;
        } else if (frame.channels() == 4) {
          cv::cvtColor(frame, frame_bgr, cv::COLOR_BGRA2BGR);
        } else {
          RCLCPP_WARN(this->get_logger(), "Skipping %s frame with unsupported channels: %s", tag.c_str(), image_file.string().c_str());
          continue;
        }

        // Resize if needed in case one frame differs unexpectedly.
        if (frame_bgr.size() != first_bgr.size()) {
          cv::resize(frame_bgr, frame_bgr, first_bgr.size());
        }

        writer.write(frame_bgr);
      }

      writer.release();
      RCLCPP_INFO(this->get_logger(), "Created %s video: %s", tag.c_str(), video_path.string().c_str());
      return true;
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "Failed creating %s video: %s", tag.c_str(), e.what());
      return false;
    }
  }

  void imgLCallback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      // Save every single image from /imgL.
      // No frame is skipped for recording.
      cv::Mat img = cv_bridge::toCvCopy(msg, msg->encoding)->image;
      saveImage(img, left_image_dir_, left_frame_count_++, msg->header.stamp, "left");

      // Show only 1 frame per second to reduce GUI overhead.
      if (shouldDisplay(last_img_l_show_time_)) {
        cv::imshow("imgL", img);
        cv::waitKey(1);
      }
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "imgL callback error: %s", e.what());
    }
  }

  void imgRCallback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    try {
      // Save every single image from /imgR.
      // No frame is skipped for recording.
      cv::Mat img = cv_bridge::toCvCopy(msg, msg->encoding)->image;
      saveImage(img, right_image_dir_, right_frame_count_++, msg->header.stamp, "right");

      // Show only 1 frame per second to reduce GUI overhead.
      if (shouldDisplay(last_img_r_show_time_)) {
        cv::imshow("imgR", img);
        cv::waitKey(1);
      }
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "imgR callback error: %s", e.what());
    }
  }

  void rgbDepthCallback(const cam_pkg::msg::RgbDepth::SharedPtr msg)
  {
    try {
      // Keep the rgb_depth visualization logic, but display only once per second.
      cv::Mat left = cv_bridge::toCvCopy(msg->left_image, msg->left_image.encoding)->image;
      cv::Mat xyz = cv_bridge::toCvCopy(msg->xyz_image, msg->xyz_image.encoding)->image;

      std::vector<cv::Mat> xyz_channels;
      cv::split(xyz, xyz_channels);
      if (xyz_channels.size() < 3) {
        RCLCPP_WARN(this->get_logger(), "rgb_depth xyz image has fewer than 3 channels.");
        return;
      }

      cv::Mat z = xyz_channels[2];

      cv::Mat z_vis;
      double minv, maxv;
      cv::minMaxLoc(z, &minv, &maxv);
      if (maxv > minv) {
        z.convertTo(z_vis, CV_8U, 255.0 / (maxv - minv), -minv * 255.0 / (maxv - minv));
      } else {
        z_vis = cv::Mat::zeros(z.size(), CV_8U);
      }

      // GUI throttling: display these windows only once per second.
      if (shouldDisplay(last_rgb_depth_show_time_)) {
        cv::imshow("rgb_depth_left", left);
        cv::imshow("rgb_depth_z", z_vis);
        cv::waitKey(1);
      }
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "rgb_depth callback error: %s", e.what());
    }
  }

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_l_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_r_;
  rclcpp::Subscription<cam_pkg::msg::RgbDepth>::SharedPtr sub_rgb_depth_;

  fs::path output_root_;
  fs::path image_root_;
  fs::path video_root_;
  fs::path left_image_dir_;
  fs::path right_image_dir_;

  std::string session_tag_;

  uint64_t left_frame_count_;
  uint64_t right_frame_count_;

  rclcpp::Time last_img_l_show_time_;
  rclcpp::Time last_img_r_show_time_;
  rclcpp::Time last_rgb_depth_show_time_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  {
    auto node = std::make_shared<CamDisplayNode>();
    rclcpp::spin(node);
  }
  rclcpp::shutdown();
  return 0;
}
```

## `common_include.h`
```cpp
#pragma once

//#include <torch/torch.h>
//#include <torch/script.h>
//#include <c10/cuda/CUDACachingAllocator.h> //for releasing GPU cache.

//utility
#include <iostream>
#include <string>
#include <chrono>
#include <atomic>
#include <thread>
#include <vector>
#include <array>
#include <queue>
#include <mutex>
#include <chrono>
#include <fstream>
#include <sstream> // For stringstream
#include <ctime>
//#include <direct.h> //WIndows - specific
#include <sys/stat.h>
#include <cmath>
#include <filesystem>
#include <iomanip>

//Matrix
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Core>

//boost : about queue
#include <boost/asio.hpp>
#include <boost/lockfree/spsc_queue.hpp>

//opencv
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
//#include <opencv2/optflow.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
//#include <opencv2/optflow/rlofflow.hpp>
//#include <opencv2/tracking.hpp>
#include "opencv2/core.hpp"
#include <opencv2/core/utility.hpp>
#include "opencv2/core/hal/hal.hpp"
#include "opencv2/core/ocl.hpp"
//#include <opencv2/tracking/tracking_legacy.hpp>

#include "cam_pkg/ximea/ximea.h"

//existed header files
#include "cam_pkg/ximea/type_definition.h"
#include "cam_pkg/ximea/display_info.h"
#include <iso646.h> 

#define SYNC_CAMERAS (1) // 1: Synchronize cameras, 0: Do not synchronize
```

## `cam_publish_node.h` : SGBM is not necessary, simply publishing image at the designated frame is sufficient.
```cpp
#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <cv_bridge/cv_bridge.h>

#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

#include <opencv2/opencv.hpp>

#include "cam_pkg/msg/rgb_depth.hpp"
#include "cam_pkg/sgbm.h"
#include "cam_pkg/common_include.h"
#include "cam_pkg/global_params.h"

class CamPublishNode : public rclcpp::Node
{
public:
  CamPublishNode();
  ~CamPublishNode();

private:
  // ── Shared stereo frame buffer ─────────────────────────────────────────
  // Produced by captureLoop, consumed by sgbmLoop.
  // Protected by frame_mutex_ / frame_cv_ / has_new_frame_.
  struct StereoFrame
  {
    cv::Mat      left;
    cv::Mat      right;
    rclcpp::Time stamp;
    uint64_t     frame_id{0};
  };

  // ── Timed shutdown ─────────────────────────────────────────────────────
  // shutdownTimerCallback() is called once by the ROS executor after
  // EXPERIMENT_DURATION_SEC seconds.  It sets stop_threads_, unblocks
  // sgbmLoop, and calls rclcpp::shutdown() so spin() returns in main().
  //
  // shutdown_timer_ type: rclcpp::TimerBase::SharedPtr
  //   create_wall_timer() always returns rclcpp::TimerBase::SharedPtr.
  //   The timer cancels itself inside the callback (one-shot behaviour).
  void shutdownTimerCallback();
  rclcpp::TimerBase::SharedPtr shutdown_timer_;

  // ── Worker thread entry points ─────────────────────────────────────────
  void captureLoop();   // Ximea acquisition → /imgL, /imgR, shared buffer
  void sgbmLoop();      // shared buffer → SGBM → /rgb_depth

  // ── Helper ────────────────────────────────────────────────────────────
  sensor_msgs::msg::Image matToImageMsg(
    const cv::Mat&      img,
    const std::string&  encoding,
    const rclcpp::Time& stamp,
    const std::string&  frame_id);

  // ── Publishers ────────────────────────────────────────────────────────
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_img_l_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_img_r_;
  rclcpp::Publisher<cam_pkg::msg::RgbDepth>::SharedPtr  pub_rgb_depth_;

  // ── Worker threads ────────────────────────────────────────────────────
  std::thread capture_thread_;
  std::thread sgbm_thread_;

  // ── Thread synchronisation ────────────────────────────────────────────
  // stop_threads_: set by shutdownTimerCallback() and the destructor to
  //   signal both worker threads to exit their loops.
  // frame_mutex_ / frame_cv_ / has_new_frame_: producer-consumer handshake
  //   between captureLoop (producer) and sgbmLoop (consumer).
  std::mutex              frame_mutex_;
  std::condition_variable frame_cv_;
  StereoFrame             latest_frame_;
  bool                    has_new_frame_{false};
  std::atomic<bool>       stop_threads_{false};

  // ── SGBM depth estimator ──────────────────────────────────────────────
  std::unique_ptr<StereoSGBMDepth> sgbm_depth_;
};
```

## `cam_publish_node.cpp` : SGBM is not necessary
```cpp
/**
 * cam_publish_node.cpp
 *
 * Stereo camera image publisher node.
 *
 * Publishes:
 *   /imgL       sensor_msgs/Image   — left  camera image (mono8)
 *   /imgR       sensor_msgs/Image   — right camera image (mono8)
 *   /rgb_depth  cam_pkg/RgbDepth    — left image + XYZ disparity (32FC3)
 *
 * Architecture
 * ────────────
 * Three concurrent threads:
 *
 *   capture_thread_  (CamPublishNode::captureLoop)
 *     Acquires synchronized stereo frames from the Ximea cameras at the
 *     configured frame rate.  Publishes /imgL and /imgR immediately after
 *     each acquisition, then deposits the frame pair into a shared buffer
 *     for the SGBM thread.
 *
 *   sgbm_thread_  (CamPublishNode::sgbmLoop)
 *     Consumes frames from the shared buffer, runs stereo SGBM depth
 *     estimation, and publishes /rgb_depth.  Runs at the same rate as
 *     the capture thread (one output per input frame).
 *
 *   ROS executor thread  (main → rclcpp::spin)
 *     Handles ROS callbacks and the shutdown timer.
 *
 * Timed shutdown
 * ──────────────
 * A one-shot ROS wall timer fires EXPERIMENT_DURATION_SEC seconds after
 * the node is constructed.  The timer callback (shutdownTimerCallback):
 *   1. Cancels the timer (one-shot: prevents re-firing).
 *   2. Sets stop_threads_ = true  → signals captureLoop and sgbmLoop to exit.
 *   3. Notifies frame_cv_         → unblocks sgbmLoop if it is waiting.
 *   4. Calls rclcpp::shutdown()   → makes rclcpp::spin() in main() return.
 *
 * main() then calls node.reset() to trigger the destructor, which joins
 * both worker threads before the process exits.
 *
 * The launch file registers an OnProcessExit handler on cam_publish_node.
 * When this node's process exits (after the timer fires and main() returns),
 * the handler calls Shutdown(), which terminates all other nodes in the
 * launch (ur_driver_node, adaptive_mpc_realworld_node, etc.).
 */

 #include "cam_pkg/cam_publish_node.h"
 #include "cam_pkg/load_config.h"
 #include "cam_pkg/global_params.h"
 #include "ament_index_cpp/get_package_share_directory.hpp"
 #include <chrono>
 
 using namespace std::chrono;
 
 // ── Experiment duration ────────────────────────────────────────────────────
 // All nodes in the launch file will be terminated EXPERIMENT_DURATION_SEC
 // seconds after cam_publish_node starts.
 //
 // Defined here (not as a ROS parameter) because it controls the lifetime
 // of the entire launch, not just this node.  Change and rebuild to adjust.
 static constexpr double EXPERIMENT_DURATION_SEC = 25.0;
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // Constructor
 // ════════════════════════════════════════════════════════════════════════════
 CamPublishNode::CamPublishNode()
 : Node("cam_publish_node")
 {
   // ── Publishers ─────────────────────────────────────────────────────────
   pub_img_l_     = this->create_publisher<sensor_msgs::msg::Image>("/imgL", 10);
   pub_img_r_     = this->create_publisher<sensor_msgs::msg::Image>("/imgR", 10);
   pub_rgb_depth_ = this->create_publisher<cam_pkg::msg::RgbDepth>("/rgb_depth", 10);
 
   // ── SGBM depth estimator ───────────────────────────────────────────────
   std::string package_share_dir =
	 ament_index_cpp::get_package_share_directory("cam_pkg");
   std::string config_path = package_share_dir + "/config/config.txt";
   SGBMConfig cfg = load_sgbm_config(config_path);
   sgbm_depth_ = std::make_unique<StereoSGBMDepth>(cfg);
 
   // ── Worker threads ─────────────────────────────────────────────────────
   // Both threads check stop_threads_ and rclcpp::ok() in their loop
   // conditions.  They are started here and joined in the destructor.
   capture_thread_ = std::thread(&CamPublishNode::captureLoop, this);
   sgbm_thread_    = std::thread(&CamPublishNode::sgbmLoop,    this);
 
   // ── Timed shutdown ─────────────────────────────────────────────────────
   // Create a one-shot wall timer that fires after EXPERIMENT_DURATION_SEC.
   //
   // std::chrono::duration<double> → std::chrono::nanoseconds conversion is
   // required because create_wall_timer() accepts std::chrono::duration.
   // duration_cast avoids floating-point precision issues.
   //
   // shutdown_timer_ is declared in cam_publish_node.h as:
   //   rclcpp::TimerBase::SharedPtr shutdown_timer_;
   // create_wall_timer() always returns rclcpp::TimerBase::SharedPtr.
   //
   // The timer cancels itself inside shutdownTimerCallback() so it fires
   // exactly once even if the executor processes it more than once.
   auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
	 std::chrono::duration<double>(EXPERIMENT_DURATION_SEC));
 
   shutdown_timer_ = this->create_wall_timer(
	 duration_ns,
	 std::bind(&CamPublishNode::shutdownTimerCallback, this));
 
   RCLCPP_INFO(this->get_logger(),
	 "CamPublishNode started. "
	 "Experiment will end in %.1f seconds.",
	 EXPERIMENT_DURATION_SEC);
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // Destructor
 //
 // Ensures both worker threads are stopped and joined before the node is
 // destroyed.  Called after rclcpp::spin() returns in main() (via node.reset()).
 // ════════════════════════════════════════════════════════════════════════════
 CamPublishNode::~CamPublishNode()
 {
   // Signal both worker threads to exit their loops.
   // This is a safety net: shutdownTimerCallback() already sets this flag,
   // but the destructor may also be called directly (e.g. on SIGINT).
   stop_threads_.store(true);
 
   // Unblock sgbmLoop if it is waiting on frame_cv_.
   // captureLoop may have already exited (stop_threads_ set), so no new
   // notify_one() will come from the producer side.
   frame_cv_.notify_all();
 
   // Join capture thread — waits for captureLoop() to return
   if (capture_thread_.joinable()) {
	 capture_thread_.join();
   }
 
   // Join SGBM thread — waits for sgbmLoop() to return
   if (sgbm_thread_.joinable()) {
	 sgbm_thread_.join();
   }
 
   RCLCPP_INFO(rclcpp::get_logger("cam_publish_node"),
	 "CamPublishNode destroyed. Both worker threads joined.");
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // shutdownTimerCallback
 //
 // Called once by the ROS executor EXPERIMENT_DURATION_SEC seconds after
 // node construction.
 //
 // Shutdown sequence:
 //   1. Cancel the timer (one-shot: prevents re-firing).
 //   2. Set stop_threads_ = true  → signals captureLoop and sgbmLoop to exit.
 //   3. Notify frame_cv_          → unblocks sgbmLoop if waiting.
 //   4. Call rclcpp::shutdown()   → makes rclcpp::spin() in main() return.
 //
 // After spin() returns, main() calls node.reset() which triggers the
 // destructor and joins both worker threads.
 //
 // Thread safety:
 //   Runs on the ROS executor thread (same thread as spin()).
 //   stop_threads_ is std::atomic<bool>  → safe to write from any thread.
 //   frame_cv_.notify_all()              → safe to call from any thread.
 //   rclcpp::shutdown()                  → safe to call from a callback.
 // ════════════════════════════════════════════════════════════════════════════
 void CamPublishNode::shutdownTimerCallback()
 {
   // ── Step 1: Cancel the timer (one-shot behaviour) ──────────────────────
   // Prevents the timer from firing again if the executor processes it
   // more than once before shutdown completes.
   shutdown_timer_->cancel();
 
   RCLCPP_INFO(this->get_logger(),
	 "Experiment duration (%.1f s) elapsed. Initiating shutdown ...",
	 EXPERIMENT_DURATION_SEC);
 
   // ── Step 2: Signal worker threads to exit ─────────────────────────────
   // captureLoop checks stop_threads_ at the top of its while loop.
   // sgbmLoop checks stop_threads_ both at the top of its while loop and
   // inside the condition_variable wait predicate.
   stop_threads_.store(true);
 
   // ── Step 3: Unblock sgbmLoop ──────────────────────────────────────────
   // If sgbmLoop is blocked in frame_cv_.wait(), notify_all() wakes it up.
   // The wait predicate checks stop_threads_, so it returns immediately
   // and the thread exits its loop.
   frame_cv_.notify_all();
 
   // ── Step 4: Shut down the ROS context ─────────────────────────────────
   // Causes rclcpp::spin() in main() to return on the next iteration.
   // The destructor is then called (via node.reset()), joining both threads.
   RCLCPP_INFO(this->get_logger(), "Calling rclcpp::shutdown().");
   rclcpp::shutdown();
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // matToImageMsg  (helper — unchanged from original)
 //
 // Converts a cv::Mat to a sensor_msgs::msg::Image using cv_bridge.
 // ════════════════════════════════════════════════════════════════════════════
 sensor_msgs::msg::Image CamPublishNode::matToImageMsg(
   const cv::Mat&      img,
   const std::string&  encoding,
   const rclcpp::Time& stamp,
   const std::string&  frame_id)
 {
   std_msgs::msg::Header header;
   header.stamp    = stamp;
   header.frame_id = frame_id;
 
   cv_bridge::CvImage cv_img(header, encoding, img);
   return *cv_img.toImageMsg();
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // captureLoop  (worker thread)
 //
 // Acquires synchronized stereo frames from the Ximea cameras and publishes
 // /imgL and /imgR.  Also deposits each frame into the shared buffer for
 // the SGBM thread.
 //
 // Loop exit condition: stop_threads_ == true OR rclcpp::ok() == false.
 // ════════════════════════════════════════════════════════════════════════════
 void CamPublishNode::captureLoop()
 {
   // ── Camera configuration (unchanged from original) ─────────────────────
   const unsigned int imgWidth      = 1024;
   const unsigned int imgHeight     = 1024;
   const unsigned int frameRate     = 100;
   const unsigned int expTime_us    = 8000;
   const int          imgGain       = 20;
   const bool         isBinning     = false;
   const std::string  leaderCamID   = "30957651";   // Left camera (Leader)
   const std::string  followerCamID = "30958851";   // Right camera (Slave)
 
 #if SYNC_CAMERAS
   std::array<Ximea, 2> cams = {
	 Ximea(imgWidth, imgHeight, frameRate, leaderCamID,   expTime_us, isBinning, false),
	 Ximea(imgWidth, imgHeight, frameRate, followerCamID, expTime_us, isBinning, true)
   };
 #else
   std::array<Ximea, 2> cams = {
	 Ximea(imgWidth, imgHeight, frameRate, leaderCamID,   expTime_us, isBinning, 0),
	 Ximea(imgWidth, imgHeight, frameRate, followerCamID, expTime_us, isBinning, 0)
   };
 #endif
 
   cams[0].SetGain(imgGain);
   cams[1].SetGain(imgGain);
 
   uint64_t frame_id = 0;
 
   // ── Capture loop ────────────────────────────────────────────────────────
   // Exits when stop_threads_ is set by shutdownTimerCallback() or when
   // the ROS context is shut down (e.g. SIGINT from the launch system).
   while (rclcpp::ok() && !stop_threads_.load()) {
	 cv::Mat left  = cams[0].GetNextImageOcvMat();
	 cv::Mat right = cams[1].GetNextImageOcvMat();
 
	 if (left.empty() || right.empty()) {
	   RCLCPP_WARN(this->get_logger(), "Empty stereo frame received.");
	   continue;
	 }
 
	 rclcpp::Time stamp = this->now();
 
	 // Publish raw stereo images immediately (low-latency path).
	 // /imgL and /imgR are consumed by track_skeleton_node and
	 // track_dlo_marker_node without waiting for SGBM to finish.
	 auto msg_l = matToImageMsg(left,  "mono8", stamp, "left_camera");
	 auto msg_r = matToImageMsg(right, "mono8", stamp, "right_camera");
	 pub_img_l_->publish(msg_l);
	 pub_img_r_->publish(msg_r);
 
	 // Deposit frame into shared buffer for the SGBM thread.
	 // The lock is held only for the copy, not for the SGBM computation.
	 {
	   std::lock_guard<std::mutex> lock(frame_mutex_);
	   latest_frame_.left     = left.clone();
	   latest_frame_.right    = right.clone();
	   latest_frame_.stamp    = stamp;
	   latest_frame_.frame_id = frame_id++;
	   has_new_frame_         = true;
	 }
	 frame_cv_.notify_one();
   }
 
   RCLCPP_INFO(this->get_logger(), "captureLoop exiting.");
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // sgbmLoop  (worker thread)
 //
 // Consumes stereo frames from the shared buffer, runs SGBM depth estimation,
 // and publishes /rgb_depth.
 //
 // Loop exit condition: stop_threads_ == true (checked in wait predicate and
 // at the top of the while loop).
 // ════════════════════════════════════════════════════════════════════════════
 void CamPublishNode::sgbmLoop()
 {
   // ── SGBM loop ────────────────────────────────────────────────────────────
   // Exits when stop_threads_ is set.  The condition_variable wait predicate
   // also checks stop_threads_, so the thread unblocks immediately when
   // shutdownTimerCallback() calls frame_cv_.notify_all().
   while (rclcpp::ok() && !stop_threads_.load()) {
	 StereoFrame frame;
 
	 {
	   std::unique_lock<std::mutex> lock(frame_mutex_);
 
	   // Wait for a new frame OR a stop signal.
	   // Predicate returns true (wait() returns) when either:
	   //   (a) has_new_frame_ == true  → new frame available, or
	   //   (b) stop_threads_  == true  → shutdown requested.
	   frame_cv_.wait(lock, [this]() {
		 return has_new_frame_ || stop_threads_.load();
	   });
 
	   // Prioritise clean shutdown: exit immediately if stop was requested,
	   // even if a frame arrived simultaneously.
	   if (stop_threads_.load()) {
		 RCLCPP_INFO(this->get_logger(), "sgbmLoop: stop signal received, exiting.");
		 return;
	   }
 
	   // Consume the latest frame (clone to release the lock quickly)
	   frame.left     = latest_frame_.left.clone();
	   frame.right    = latest_frame_.right.clone();
	   frame.stamp    = latest_frame_.stamp;
	   frame.frame_id = latest_frame_.frame_id;
	   has_new_frame_ = false;
	 }
 
	 if (frame.left.empty() || frame.right.empty()) {
	   continue;
	 }
 
	 // ── SGBM depth computation ─────────────────────────────────────────────
	 // Measure wall-clock time for performance monitoring.
	 auto t1 = steady_clock::now();
 
	 // Use full-resolution images (no downscaling).
	 // Downscaling to half resolution (commented out below) reduces compute
	 // time by ~4× but degrades depth quality:
	 //   cv::resize(frame.left,  left_half,  cv::Size(), 0.5, 0.5, cv::INTER_AREA);
	 //   cv::resize(frame.right, right_half, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
	 cv::Mat left_half  = frame.left;
	 cv::Mat right_half = frame.right;
 
	 cv::Mat left_rectified, right_rectified;
	 cv::Mat disparity_vis, depth_vis, depth_meters, points_3d_half;
 
	 sgbm_depth_->compute(
	   left_half,
	   right_half,
	   left_rectified,
	   right_rectified,
	   disparity_vis,
	   depth_vis,
	   depth_meters,
	   points_3d_half);
 
	 if (points_3d_half.empty()) {
	   RCLCPP_WARN(this->get_logger(), "SGBM returned empty 3D points.");
	   continue;
	 }
 
	 // Resize XYZ map back to the original image resolution using nearest-
	 // neighbour interpolation (preserves depth values without blending).
	 cv::Mat points_3d_full;
	 cv::resize(
	   points_3d_half,
	   points_3d_full,
	   frame.left.size(),
	   0.0, 0.0,
	   cv::INTER_NEAREST);
 
	 // ── Build and publish /rgb_depth ───────────────────────────────────────
	 cam_pkg::msg::RgbDepth out_msg;
	 out_msg.header.stamp    = frame.stamp;
	 out_msg.header.frame_id = "left_camera";
	 out_msg.left_image      = matToImageMsg(frame.left,     "mono8", frame.stamp, "left_camera");
	 out_msg.xyz_image       = matToImageMsg(points_3d_full, "32FC3", frame.stamp, "left_camera");
 
	 auto t2 = steady_clock::now();
	 auto duration_ms = duration_cast<milliseconds>(t2 - t1).count();
	 RCLCPP_INFO(this->get_logger(), "SGBM compute time: %ld ms", duration_ms);
 
	 pub_rgb_depth_->publish(out_msg);
   }
 
   RCLCPP_INFO(this->get_logger(), "sgbmLoop exiting.");
 }
 
 
 // ════════════════════════════════════════════════════════════════════════════
 // main
 //
 // Standard ROS 2 node entry point.
 //
 // Lifecycle:
 //   1. rclcpp::init()        — initialise ROS context
 //   2. make_shared<Node>()   — construct node, start worker threads,
 //                              arm shutdown_timer_ for EXPERIMENT_DURATION_SEC
 //   3. rclcpp::spin()        — process callbacks until rclcpp::shutdown()
 //                              is called by shutdownTimerCallback()
 //   4. node.reset()          — destroy node: destructor joins worker threads
 //   5. rclcpp::shutdown()    — already called; idempotent, explicit for clarity
 //   6. return 0              — process exits; launch OnProcessExit handler
 //                              detects this and calls Shutdown() for all
 //                              remaining nodes in the launch
 // ════════════════════════════════════════════════════════════════════════════
 int main(int argc, char** argv)
 {
   rclcpp::init(argc, argv);
 
   auto node = std::make_shared<CamPublishNode>();
 
   // spin() blocks until rclcpp::shutdown() is called.
   // shutdownTimerCallback() calls rclcpp::shutdown() after
   // EXPERIMENT_DURATION_SEC seconds.
   rclcpp::spin(node);
 
   // Explicitly reset the shared_ptr to trigger the destructor NOW,
   // before rclcpp::shutdown() cleans up the ROS context.
   // This ensures both worker threads are joined while the ROS logger
   // is still functional (so the destructor log message appears).
   node.reset();
 
   // rclcpp::shutdown() was already called by shutdownTimerCallback().
   // Calling it again here is safe (idempotent) and makes the shutdown
   // sequence explicit for readers of this code.
   rclcpp::shutdown();
 
   return 0;
   // Process exits here.  The launch system's OnProcessExit handler
   // (registered in realworld_adaptive_mpc_marker_force.launch.py) detects
   // this exit and calls Shutdown(), terminating all other nodes.
 }
```

## `cam_sysem.launch.py`
```python
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='cam_pkg',
            executable='cam_publish_node',
            name='cam_publish_node',
            output='screen'
        ),
        Node(
            package='cam_pkg',
            executable='cam_display_node',
            name='cam_display_node',
            output='screen'
        ),
    ])
```

## `CMakeLists.txt` : update to include only the necessary things.
```text
cmake_minimum_required(VERSION 3.16)
project(cam_pkg)

# =========================================================
# Build configuration
# =========================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# =========================================================
# Dependencies
# =========================================================
find_package(ament_cmake REQUIRED)

# ROS2 packages
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rosidl_default_runtime REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Other dependencies
set(OpenCV_DIR "/usr/local/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# =========================================================
# Custom messages
# =========================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RgbDepth.msg"
  "msg/Point2D.msg"
  "msg/Point3D.msg"
  "msg/TrackedPoint.msg"
  "msg/TrackedPointArray.msg"
  DEPENDENCIES std_msgs sensor_msgs
)

# =========================================================
# XIMEA SDK
# =========================================================
set(XIMEA_INCLUDE_DIR "/opt/XIMEA/include")
set(XIMEA_LIBRARY "/usr/lib/libm3api.so")
set(XIMEA_OPENCV_WRAPPER_DIR "/opt/XIMEA/samples/_libs/xiAPIplusOpenCV")

if(NOT EXISTS "${XIMEA_INCLUDE_DIR}")
  message(FATAL_ERROR "XIMEA include directory not found: ${XIMEA_INCLUDE_DIR}")
endif()

if(NOT EXISTS "${XIMEA_LIBRARY}")
  message(FATAL_ERROR "XIMEA library not found: ${XIMEA_LIBRARY}")
endif()

if(NOT EXISTS "${XIMEA_OPENCV_WRAPPER_DIR}/xiApiPlusOcv.hpp")
  message(FATAL_ERROR "XIMEA OpenCV wrapper header not found: ${XIMEA_OPENCV_WRAPPER_DIR}/xiApiPlusOcv.hpp")
endif()

message(STATUS "XIMEA include dir: ${XIMEA_INCLUDE_DIR}")
message(STATUS "XIMEA library: ${XIMEA_LIBRARY}")

# =========================================================
# Core library
# =========================================================
add_library(cam_core
  src/load_config.cpp
  src/global_params.cpp
  src/sgbm.cpp
  src/ximea/display_info.cpp
  src/ximea/ximea.cpp
  /opt/XIMEA/samples/_libs/xiAPIplusOpenCV/xiApiPlusOcv.cpp
)

target_include_directories(cam_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${XIMEA_INCLUDE_DIR}
  ${XIMEA_OPENCV_WRAPPER_DIR}
)

ament_target_dependencies(cam_core
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  cv_bridge
)

target_link_libraries(cam_core
  Eigen3::Eigen
  ${OpenCV_LIBS}
  ${XIMEA_LIBRARY}
)

message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# =========================================================
# Executables
# =========================================================

add_executable(cam_publish_node
  src/cam_publish_node.cpp
)
target_link_libraries(cam_publish_node cam_core)
ament_target_dependencies(cam_publish_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  ament_index_cpp
)
rosidl_target_interfaces(cam_publish_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

add_executable(cam_display_node
  src/cam_display_node.cpp
)
target_link_libraries(cam_display_node cam_core)
ament_target_dependencies(cam_display_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Display node for skeleton and DLO tracking.
add_executable(cam_display_skeleton_dlo_node
  src/cam_display_skeleton_dlo_node.cpp
)
target_link_libraries(cam_display_skeleton_dlo_node cam_core)
ament_target_dependencies(cam_display_skeleton_dlo_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_skeleton_dlo_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Display node for skeleton and DLO tracking, and UR FT measurements.
add_executable(cam_display_skeleton_dlo_ft_node
  src/cam_display_skeleton_dlo_ft_node.cpp
)
target_link_libraries(cam_display_skeleton_dlo_ft_node cam_core)
ament_target_dependencies(cam_display_skeleton_dlo_ft_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(cam_display_skeleton_dlo_ft_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

#Topic converter
add_executable(topic_converter_node
  src/topic_converter_node.cpp
)
target_link_libraries(topic_converter_node cam_core)
ament_target_dependencies(topic_converter_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
)
rosidl_target_interfaces(topic_converter_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

# Offline test code
#video image publisher

add_executable(video_image_publish_node
  src/video_image_publish_node.cpp
)
target_link_libraries(video_image_publish_node cam_core)
ament_target_dependencies(video_image_publish_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  ament_index_cpp
)
rosidl_target_interfaces(video_image_publish_node
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

add_executable(test_video
  src/test_sgbm_video.cpp
)
target_link_libraries(test_video cam_core)
ament_target_dependencies(test_video
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
)

add_executable(test_ximea
  src/test_ximea.cpp
)
target_link_libraries(test_ximea cam_core)
ament_target_dependencies(test_ximea
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
)

# =========================================================
# Install
# =========================================================
install(
  TARGETS cam_core
  EXPORT export_cam_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  TARGETS
    cam_publish_node
    cam_display_node
    cam_display_skeleton_dlo_node
	cam_display_skeleton_dlo_ft_node
    video_image_publish_node
	topic_converter_node
	test_video
    test_ximea
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/config")
  install(
    DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/launch")
  install(
    DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch
  )
endif()

# =========================================================
# Export
# =========================================================
ament_export_targets(export_cam_core HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  ament_index_cpp
  cv_bridge
  Eigen3
  rosidl_default_runtime
)

ament_package()
```

## `pakage.xml` : update with only necessary things
```xml
<?xml version="1.0"?>
<package format="3">
  <name>cam_pkg</name>
  <version>0.0.0</version>
  <description>Camera image capturing, depth publishing, and tracking messages</description>

  <maintainer email="kawawaki@g.ecc.u-tokyo.ac.jp">yuki</maintainer>
  <license>Apache-2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>
  <buildtool_depend>rosidl_default_generators</buildtool_depend>

  <depend>rclcpp</depend>
  <depend>geometry_msgs</depend>
  <depend>std_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>cv_bridge</depend>
  <depend>ament_index_cpp</depend>

  <exec_depend>rosidl_default_runtime</exec_depend>

  <member_of_group>rosidl_interface_packages</member_of_group>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

## `data_logger_node.cpp`
```cpp
#include <rclcpp/rclcpp.hpp>

#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>

#include <Eigen/Dense>

#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>
#include <filesystem>
#include <sstream>

using std::placeholders::_1;
namespace fs = std::filesystem;

namespace dlo_model_pkg {

class DataLoggerNode : public rclcpp::Node
{
public:
    DataLoggerNode()
        : Node("data_logger_node")
    {
        result_dir_ = this->declare_parameter<std::string>(
            "result_dir",
            std::string(std::getenv("HOME")) + "/hrc_rope_turning/default");

        n_fps_ = this->declare_parameter<int>("n_fps", 10);
        n_hidden_ = this->declare_parameter<int>("n_hidden", 128);

        fs::create_directories(result_dir_);
        csv_path_ = result_dir_ + "/result.csv";
        ref_csv_path_ = result_dir_ + "/reference_trajectory.csv";

        openCsv();

        // --------------------------------------------------
        // Subscribers
        // --------------------------------------------------
        sub_time_ = this->create_subscription<std_msgs::msg::Float64>(
            "/time", 10, std::bind(&DataLoggerNode::timeCallback, this, _1));

        sub_length_dlo_ = this->create_subscription<std_msgs::msg::Float64>(
            "/length_dlo", 10, std::bind(&DataLoggerNode::lengthCallback, this, _1));

        sub_xdlo_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/xdlo", 10, std::bind(&DataLoggerNode::xdloCallback, this, _1));

        sub_human_pose_ = this->create_subscription<geometry_msgs::msg::PoseArray>(
            "/human_keypoints_pose", 10, std::bind(&DataLoggerNode::humanPoseCallback, this, _1));

        sub_robot_pose_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/robot_ee_pose", 10, std::bind(&DataLoggerNode::robotPoseCallback, this, _1));

        sub_xdot_dlo_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/xdot_dlo", 10, std::bind(&DataLoggerNode::xdotDloCallback, this, _1));

        sub_wrist_twist_ = this->create_subscription<geometry_msgs::msg::TwistStamped>(
            "/wrist_twist", 10, std::bind(&DataLoggerNode::wristTwistCallback, this, _1));

        sub_robot_twist_ = this->create_subscription<geometry_msgs::msg::TwistStamped>(
            "/robot_ee_twist", 10, std::bind(&DataLoggerNode::robotTwistCallback, this, _1));

        sub_q_robot_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "/q_robot", 10, std::bind(&DataLoggerNode::qRobotCallback, this, _1));

        sub_jacobian_dlo_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/jacobian_dlo", 10, std::bind(&DataLoggerNode::jacobianCallback, this, _1));

        sub_qdot_cmd_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/robot_qdot_cmd", 10, std::bind(&DataLoggerNode::qdotCmdCallback, this, _1));
        sub_robot_config_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/robot_config", 10, std::bind(&DataLoggerNode::robotConfigCallback, this, _1));
        sub_reference_trajectory_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
            "/reference_trajectory", 10, std::bind(&DataLoggerNode::referenceTrajectoryCallback, this, _1));
   

        RCLCPP_INFO(this->get_logger(), "data_logger_node started. Writing CSV to: %s, %s", csv_path_.c_str(), ref_csv_path_.c_str());
   
    }

    ~DataLoggerNode()
    {
        if (csv_.is_open()) {
            csv_.flush();
            csv_.close();
        }

        if (ref_csv_.is_open()) {
            ref_csv_.flush();
            ref_csv_.close();
        }
    }

private:
    void openCsv()
    {
        csv_.open(csv_path_, std::ios::out);
        if (!csv_.is_open()) {
            throw std::runtime_error("Failed to open CSV file: " + csv_path_);
        }

        //time, sim_time, human_pose,robot_eef_pose,dlo_fps
        ref_csv_.open(ref_csv_path_, std::ios::out);
        if (!ref_csv_.is_open()) {
            throw std::runtime_error("Failed to open CSV file: " + ref_csv_path_);
        }

        writeHeader();
    }

    void writeHeader()
    {
        csv_ << "ros_time,sim_time,length_dlo,";

        for (int i = 0; i < 3 * n_fps_; ++i) {
            csv_ << "xdlo_" << i << ",";
        }

        // shoulder, elbow, wrist pose (7*3)
        const char* joint_names[3] = {"shoulder", "elbow", "wrist"};
        for (int j = 0; j < 3; ++j) {
            csv_ << joint_names[j] << "_px,"
                 << joint_names[j] << "_py,"
                 << joint_names[j] << "_pz,"
                 << joint_names[j] << "_qx,"
                 << joint_names[j] << "_qy,"
                 << joint_names[j] << "_qz,"
                 << joint_names[j] << "_qw,";
        }

        csv_ << "robot_px,robot_py,robot_pz,robot_qx,robot_qy,robot_qz,robot_qw,";

        for (int i = 0; i < 3 * n_fps_; ++i) {
            csv_ << "xdot_dlo_" << i << ",";
        }

        csv_ << "wrist_vx,wrist_vy,wrist_vz,wrist_wx,wrist_wy,wrist_wz,";
        csv_ << "robot_vx,robot_vy,robot_vz,robot_wx,robot_wy,robot_wz,";

        for (int i = 0; i < 6; ++i) {
            csv_ << "q_robot_" << i << ",";
        }

        for (int i = 0; i < 6; ++i) {
            csv_ << "qdot_cmd_" << i << ",";
        }

        // Jacobian headers [3*n_fps_*12, n_hidden_]
        //for (int i = 0; i < 3 * n_fps_ * 12 * n_hidden_; ++i) {
        //	csv_ << "j_" << i;
        //	if (i < 3 * n_fps_ * 12 * n_hidden_ - 1) csv_ << ",";
        //}
        
        //csv_ << ","; 
        
        //robot config. (x,y,z,rx,ry,rz) * 6 joints.
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                csv_ << "robot_config_" << i << "_" << j;
                if (!(i == 5 && j == 5)) csv_ << ",";
            }
        }
        csv_ << "\n";
    }


    void tryWriteRow()
    {
        if (!isReady()) return;
        if (!new_time_) return;

        auto ensureSize = [](Eigen::VectorXd& v, int n)
        {
            if (v.size() != n) {
                v = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::quiet_NaN());
            }
        };

        ensureSize(xdot_dlo_, 3 * n_fps_);
        ensureSize(wrist_twist_, 6);
        ensureSize(robot_twist_, 6);
        ensureSize(q_robot_, 6);
        ensureSize(qdot_cmd_, 6);
        //ensureSize(jacobian_dlo_, 3 * n_fps_ * 12 * n_hidden_);
        ensureSize(robot_config_, 36);

        csv_ << std::fixed << std::setprecision(9);
        csv_ << this->now().seconds() << "," << sim_time_ << "," << length_dlo_ << ",";

        writeVector(xdlo_);
        writeVector(human_pose_all_);
        writeVector(robot_pose_);
        writeVector(xdot_dlo_);
        writeVector(wrist_twist_);
        writeVector(robot_twist_);
        writeVector(q_robot_);
        writeVector(qdot_cmd_);
        //writeVector(jacobian_dlo_);
        writeVector(robot_config_, false);

        csv_ << "\n";
        csv_.flush();

        new_time_ = false;
    }

    void tryWriteRowRef()
    {
        if (!isReadyRef()) return;
        if (!new_time_ref_) return;

        auto ensureSize = [](Eigen::VectorXd& v, int n)
        {
            if (v.size() % n != 0) {
                v = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::quiet_NaN());
            }
        };

        int size_ref = 7+7+3*n_fps_;//human pose + robot eef pose + dlo_fps
        ensureSize(reference_trajectory_, size_ref);

        ref_csv_ << std::fixed << std::setprecision(9);
        ref_csv_ << this->now().seconds() << "," << sim_time_ << ",";

        writeVectorRef(reference_trajectory_,false);

        ref_csv_ << "\n";
        ref_csv_.flush();

        new_time_ref_ = false;
    }

    void writeVector(const Eigen::VectorXd& x, bool trailing_comma = true)
    {
        for (int i = 0; i < x.size(); ++i) {
            csv_ << x(i);
            if (i < x.size() - 1) {//not last element
                csv_ << ",";
            } else if (trailing_comma) {//last element.
                csv_ << ",";
            }
        }
    }

    void writeVectorRef(const Eigen::VectorXd& x, bool trailing_comma = true)
    {
        for (int i = 0; i < x.size(); ++i) {
            ref_csv_ << x(i);
            if (i < x.size() - 1) {//not last element.
                ref_csv_ << ",";
            } else if (trailing_comma) {//last element.
                ref_csv_ << ",";
            }
        }
    }

    bool isReady() const
    {
        return has_time_
            && has_length_
            && has_xdlo_
            && has_human_pose_
            && has_robot_pose_
            && has_xdot_dlo_
            && has_wrist_twist_
            && has_robot_twist_
            && has_q_robot_
            && has_qdot_cmd_
            //&& has_jacobian_
            && has_robot_config_;
    }

    bool isReadyRef() const
    {
        return has_time_
            && has_reference_trajectory_;
    }

    // --------------------------------------------------
    // Callbacks
    // --------------------------------------------------
    void timeCallback(const std_msgs::msg::Float64::SharedPtr msg)
    {
        sim_time_ = msg->data;
        has_time_ = true;
        new_time_ = true;
        new_time_ref_=true;
        tryWriteRow();
    }

    void lengthCallback(const std_msgs::msg::Float64::SharedPtr msg)
    {
        length_dlo_ = msg->data;
        has_length_ = true;
    }

    void xdloCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (static_cast<int>(msg->data.size()) != 3 * n_fps_) return;
        xdlo_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), msg->data.size());
        has_xdlo_ = true;
    }

    void humanPoseCallback(const geometry_msgs::msg::PoseArray::SharedPtr msg)
    {
        if (msg->poses.size() != 3) return;

        human_pose_all_ = Eigen::VectorXd::Zero(21);
        for (int j = 0; j < 3; ++j) {
            human_pose_all_(7 * j + 0) = msg->poses[j].position.x;
            human_pose_all_(7 * j + 1) = msg->poses[j].position.y;
            human_pose_all_(7 * j + 2) = msg->poses[j].position.z;
            human_pose_all_(7 * j + 3) = msg->poses[j].orientation.x;
            human_pose_all_(7 * j + 4) = msg->poses[j].orientation.y;
            human_pose_all_(7 * j + 5) = msg->poses[j].orientation.z;
            human_pose_all_(7 * j + 6) = msg->poses[j].orientation.w;
        }
        has_human_pose_ = true;
    }

    void robotPoseCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
    {
        robot_pose_ = Eigen::VectorXd::Zero(7);
        robot_pose_(0) = msg->pose.position.x;
        robot_pose_(1) = msg->pose.position.y;
        robot_pose_(2) = msg->pose.position.z;
        robot_pose_(3) = msg->pose.orientation.x;
        robot_pose_(4) = msg->pose.orientation.y;
        robot_pose_(5) = msg->pose.orientation.z;
        robot_pose_(6) = msg->pose.orientation.w;
        has_robot_pose_ = true;
    }

    void xdotDloCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (static_cast<int>(msg->data.size()) != 3 * n_fps_) return;
        xdot_dlo_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), msg->data.size());
        has_xdot_dlo_ = true;
    }

    void wristTwistCallback(const geometry_msgs::msg::TwistStamped::SharedPtr msg)
    {
        wrist_twist_ = Eigen::VectorXd::Zero(6);
        wrist_twist_(0) = msg->twist.linear.x;
        wrist_twist_(1) = msg->twist.linear.y;
        wrist_twist_(2) = msg->twist.linear.z;
        wrist_twist_(3) = msg->twist.angular.x;
        wrist_twist_(4) = msg->twist.angular.y;
        wrist_twist_(5) = msg->twist.angular.z;
        has_wrist_twist_ = true;
    }

    void robotTwistCallback(const geometry_msgs::msg::TwistStamped::SharedPtr msg)
    {
        robot_twist_ = Eigen::VectorXd::Zero(6);
        robot_twist_(0) = msg->twist.linear.x;
        robot_twist_(1) = msg->twist.linear.y;
        robot_twist_(2) = msg->twist.linear.z;
        robot_twist_(3) = msg->twist.angular.x;
        robot_twist_(4) = msg->twist.angular.y;
        robot_twist_(5) = msg->twist.angular.z;
        has_robot_twist_ = true;
    }

    void qRobotCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        if (msg->position.size() < 6) return;
        q_robot_ = Eigen::VectorXd::Zero(6);
        for (int i = 0; i < 6; ++i) q_robot_(i) = msg->position[i];
        has_q_robot_ = true;
    }

    void jacobianCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        // The Jacobian W_cpu is published from adaptive_jacobian_node as shape (3*n_fps_*12, n_hidden_) flattened to 1D (row-major)
        // See train_jacobian_pkg/src/adaptive_jacobian_node.cpp lines 394-403 for publishing details.
        const int expected_size = 3 * n_fps_ * 12 * n_hidden_;
        if (static_cast<int>(msg->data.size()) != expected_size)
            return;
        // Map the 1D buffer into an Eigen vector; downstream code can .reshaped(3 * n_fps_ * 12, n_hidden_) if needed
        jacobian_dlo_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), expected_size);
        has_jacobian_ = true;
    }

    void qdotCmdCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        if (msg->data.size() != 6) return;
        qdot_cmd_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), 6);
        has_qdot_cmd_ = true;
    }

    void robotConfigCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        // Expecting a 6x6 matrix flattened in row-major order
        if (msg->data.size() != 36) return;
        robot_config_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), 36);
        has_robot_config_ = true;
    }

    void referenceTrajectoryCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg)
    {
        // Expecting a 6x6 matrix flattened in row-major order
        // data is (n_stepe_mpc, 7+7+3*n_fps_)
        if (msg->data.size() % (7+7+3*n_fps_)!=0) return;
        reference_trajectory_ = Eigen::Map<const Eigen::VectorXd>(msg->data.data(), msg->data.size());
   
        has_reference_trajectory_ = true;
        tryWriteRowRef();
    }

private:
    // config
    std::string result_dir_;
    std::string csv_path_, ref_csv_path_;
    int n_fps_{10};
    int n_hidden_{128};
    // csv
    std::ofstream csv_,ref_csv_;

    // latest values
    double sim_time_{0.0};
    double length_dlo_{1.0};

    Eigen::VectorXd xdlo_;
    Eigen::VectorXd human_pose_all_;  // 7*3
    Eigen::VectorXd robot_pose_;      // 7
    Eigen::VectorXd xdot_dlo_;
    Eigen::VectorXd wrist_twist_;     // 6
    Eigen::VectorXd robot_twist_;     // 6
    Eigen::VectorXd q_robot_;         // 6
    Eigen::VectorXd qdot_cmd_;        // 6
    Eigen::VectorXd jacobian_dlo_;    // 3*n_fps*12 flattened
    Eigen::VectorXd robot_config_;    //6*6
    Eigen::VectorXd reference_trajectory_; //N_step*(7+7+3*n_fps)
    // flags
    bool has_time_{false};
    bool new_time_{false};
    bool new_time_ref_{false};
    bool has_length_{false};
    bool has_xdlo_{false};
    bool has_human_pose_{false};
    bool has_robot_pose_{false};
    bool has_xdot_dlo_{false};
    bool has_wrist_twist_{false};
    bool has_robot_twist_{false};
    bool has_q_robot_{false};
    bool has_qdot_cmd_{false};
    bool has_jacobian_{false};
    bool has_robot_config_{false};
    bool has_reference_trajectory_{false};

    // subscriptions
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_time_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_length_dlo_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_xdlo_;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr sub_human_pose_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr sub_robot_pose_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_xdot_dlo_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr sub_wrist_twist_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr sub_robot_twist_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_q_robot_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_jacobian_dlo_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_qdot_cmd_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_robot_config_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_reference_trajectory_;
};

} // namespace dlo_model_pkg

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<dlo_model_pkg::DataLoggerNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
```