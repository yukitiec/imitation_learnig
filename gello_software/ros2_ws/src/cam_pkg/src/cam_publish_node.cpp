#include "cam_pkg/cam_publish_node.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

//constructor
CamPublishNode::CamPublishNode() : Node("cam_publish_node")
{
	mode_ = declare_parameter<std::string>("camera_mode","ximea");
	fps_=declare_parameter<int>("capture_fps",60);
	width_=declare_parameter<int>("ximea.width",1024);
	height_=declare_parameter<int>("ximea.height",1024);
	exposure_us_=declare_parameter<int>("ximea.exposure_us",14000);
	gain_=declare_parameter<int>("ximea.gain",20);
	binning_=declare_parameter<bool>("ximea.binning",false);
	leader_serial_=declare_parameter<std::string>("ximea.leader_serial","30957651");
	follower_serial_=declare_parameter<std::string>("ximea.follower_serial","30958851");
	rs_rgb_topic_=declare_parameter<std::string>("realsense.rgb_topic","/camera/camera/color/image_raw");
	rs_depth_topic_=declare_parameter<std::string>("realsense.depth_topic","/camera/camera/depth/image_rect_raw");
	queue_size_=declare_parameter<int>("sync_queue_size",120);
	max_sync_error_sec_=declare_parameter<double>("max_sync_error_sec",0.012);
	
	if(mode_!="ximea"&&mode_!="realsense")
		throw std::invalid_argument("camera_mode must be ximea or realsense");

	pair_pub_=create_publisher<cam_pkg::msg::SynchronizedImages>(
		"/camera/synchronized_images",rclcpp::QoS(queue_size_).reliable());
	
	if(mode_=="ximea")
		capture_thread_=std::thread(&CamPublishNode::captureXimeaPair,this);
	else{
		auto q=rclcpp::SensorDataQoS().keep_last(queue_size_);
		rgb_sub_.subscribe(this,rs_rgb_topic_,q.get_rmw_qos_profile());
		depth_sub_.subscribe(this,rs_depth_topic_,q.get_rmw_qos_profile());
		rs_sync_=std::make_shared<message_filters::Synchronizer<Policy>>(Policy(queue_size_),rgb_sub_,depth_sub_);
		rs_sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(max_sync_error_sec_));
		rs_sync_->registerCallback(std::bind(&CamPublishNode::realsensePair,this,std::placeholders::_1,std::placeholders::_2));
	}
	
	RCLCPP_INFO(get_logger(),"Camera mode: %s, requested FPS: %d",mode_.c_str(),fps_);
}


CamPublishNode::~CamPublishNode(){
	stop_=true;
	if(capture_thread_.joinable())
		capture_thread_.join();
}
	
sensor_msgs::msg::Image CamPublishNode::toMsg(const cv::Mat&i,
	const std::string&e,
	const rclcpp::Time&t,
	const std::string&f)
{
	std_msgs::msg::Header h;
	h.stamp=t;
	h.frame_id=f;
	return *cv_bridge::CvImage(h,e,i).toImageMsg();
}

void CamPublishNode::publishPair(
	const Image&a, const Image&b, const std::string&s,
	const std::string& n1, const std::string&n2, double err)
{
	cam_pkg::msg::SynchronizedImages m;
	m.header.stamp=rclcpp::Time(a.header.stamp)>rclcpp::Time(b.header.stamp)? a.header.stamp:b.header.stamp;
	m.frame_index=frame_index_++;
	m.source=s;
	m.image1_name=n1;
	m.image2_name=n2;
	m.image1=a;
	m.image2=b;
	m.synchronization_error_sec=err;
	pair_pub_->publish(m);
}

void CamPublishNode::captureXimeaPair()
{
	try{
		#if SYNC_CAMERAS
			std::array<Ximea,2> c={
				Ximea(width_,height_,fps_,leader_serial_,exposure_us_,binning_,false),
				Ximea(width_,height_,fps_,follower_serial_,exposure_us_,binning_,true)
			};
		#else
			std::array<Ximea,2>c={
				Ximea(width_,height_,fps_,leader_serial_,exposure_us_,binning_,false),
				Ximea(width_,height_,fps_,follower_serial_,exposure_us_,binning_,false)
			};
		#endif
	
		c[0].SetGain(gain_);c[1].SetGain(gain_);
		while(rclcpp::ok()&&!stop_){
			cv::Mat l=c[0].GetNextImageOcvMat(),r=c[1].GetNextImageOcvMat();
			if(l.empty()||r.empty())
				continue;
			auto t=now();
			auto lm=toMsg(l,l.channels()==1?"mono8":"bgr8",t,"ximea_left");
			auto rm=toMsg(r,r.channels()==1?"mono8":"bgr8",t,"ximea_right");
			publishPair(lm,rm,"ximea","left","right",0.0);
		}
 	}catch(const std::exception&e){
		RCLCPP_FATAL(get_logger(),"XIMEA capture failed: %s",e.what());
		stop_=true;
	}
}

void CamPublishNode::realsensePair(
	const Image::ConstSharedPtr&rgb,const Image::ConstSharedPtr&depth)
{
	double e=std::abs(
		(rclcpp::Time(rgb->header.stamp)-rclcpp::Time(depth->header.stamp)).seconds()
	);
	
	if(e<=max_sync_error_sec_)
		publishPair(*rgb,*depth,"realsense","rgb","depth",e);
}

int main(int argc,char**argv){
	rclcpp::init(argc,argv);
	auto n=std::make_shared<CamPublishNode>();
	rclcpp::executors::MultiThreadedExecutor e;
	e.add_node(n);
	e.spin();
	rclcpp::shutdown();
}
