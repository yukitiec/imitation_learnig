#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <atomic>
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

	using Image=sensor_msgs::msg::Image;
	using Policy=message_filters::sync_policies::ApproximateTime<Image,Image>;

	void captureXimeaPair();
	
	void realsensePair(const Image::ConstSharedPtr&,const Image::ConstSharedPtr&);
	
	sensor_msgs::msg::Image toMsg(
		const cv::Mat&,
		const std::string&,
		const rclcpp::Time&,
		const std::string&
	);

	void publishPair(const Image&, const Image&,const 
		std::string&, const std::string&, const std::string&,
		double
	);

	std::string mode_, leader_serial_, follower_serial_, rs_rgb_topic_, rs_depth_topic_;
	int width_, height_, fps_, exposure_us_, gain_,queue_size_;
	bool binning_;
	double max_sync_error_sec_;
	std::atomic<bool> stop_{false};
	std::thread capture_thread_;
	uint64_t frame_index_{0};
	rclcpp::Publisher<cam_pkg::msg::SynchronizedImages>::SharedPtr pair_pub_;
	message_filters::Subscriber<Image> rgb_sub_, depth_sub_;
	std::shared_ptr<message_filters::Synchronizer<Policy>> rs_sync_;
};
