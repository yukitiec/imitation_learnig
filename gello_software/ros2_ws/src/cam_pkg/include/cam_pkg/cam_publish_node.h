#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include "cam_pkg/msg/synchronized_images.hpp"
#include "cam_pkg/ximea/ximea.h"


class CamPublishNode:public rclcpp::Node{
public:
CamPublishNode();
~CamPublishNode() override;
private:

using Image = sensor_msgs::msg::Image;

using Policy = message_filters::sync_policies::ApproximateTime<
	Image,
	Image>;

sensor_msgs::msg::Image toMsg(
	const cv::Mat & image,
	const std::string & encoding,
	const rclcpp::Time & stamp,
	const std::string & frame_id);
	
void publishPair(
	const Image & image1,
	const Image & image2,
	const std::string & source,
	const std::string & image1_name,
	const std::string & image2_name,
	double synchronization_error_sec);

void captureXimeaPair();

void realsensePair(
	const Image::ConstSharedPtr & rgb,
	const Image::ConstSharedPtr & depth);

//class variables.
std::string mode_;
std::string leader_serial_;
std::string follower_serial_;
std::string rs_rgb_topic_;
std::string rs_depth_topic_;

int width_{1024};
int height_{1024};
int fps_{60};
int exposure_us_{14000};
int gain_{20};
int queue_size_{120};

bool binning_{false};
double max_sync_error_sec_{0.012};

std::atomic<bool> stop_{false};
std::thread capture_thread_;
std::uint64_t frame_index_{0};

rclcpp::Publisher<
	cam_pkg::msg::SynchronizedImages>::SharedPtr pair_pub_;

message_filters::Subscriber<Image> rgb_sub_;
message_filters::Subscriber<Image> depth_sub_;

std::shared_ptr<
	message_filters::Synchronizer<Policy>> rs_sync_;
};
