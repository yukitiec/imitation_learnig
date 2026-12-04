#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include "cam_pkg/msg/synchronized_images.hpp"


namespace fs=std::filesystem;
struct S{
	rclcpp::Time t;
	std::vector<double>v;
};

class Logger:public rclcpp::Node{
public:

//constructor
Logger():Node("data_logger_node"){
	root_=declare_parameter<std::string>("output_root","/gello/datasets");
	episode_=declare_parameter<std::string>("episode_name","episode_000000");
	age_=declare_parameter<double>("max_state_age_sec",.05);
	quality_=declare_parameter<int>("jpeg_quality",95);
	flush_=declare_parameter<int>("flush_every_n_frames",30);
	
	dir_=fs::path(root_)/episode_;
	fs::create_directories(dir_/"images"/"image1");
	fs::create_directories(dir_/"images"/"image2");
	csv_.open(dir_/"data.csv");
	if (!csv_)
		throw std::runtime_error("Cannot create data.csv");
	header();
	auto q=rclcpp::SensorDataQoS().keep_last(1000);

	//subscriber
	pair_=create_subscription<cam_pkg::msg::SynchronizedImages>(
		"/camera/synchronized_images",rclcpp::QoS(120).reliable(),[this](auto m){pair(m);}
	);
	//propioception
	qg_=create_subscription<std_msgs::msg::Float64MultiArray>(
		"/q_gello",q,[this](auto m){push(qgs_,m->data,now());}
	);
	gr_=create_subscription<std_msgs::msg::Float64>(
		"/gripper_gello",q,[this](auto m){push(grs_,{m->data},now());}
	);
	qr_=create_subscription<sensor_msgs::msg::JointState>(
		"/q_robot",q,[this](auto m){push(qrs_,m->position,rclcpp::Time(m->header.stamp));}
	);
	pose_=create_subscription<geometry_msgs::msg::PoseStamped>(
		"/robot_ee_pose",q,
		[this](auto m){push(ps_,{
			m->pose.position.x,m->pose.position.y,m->pose.position.z,
			m->pose.orientation.x,m->pose.orientation.y,m->pose.orientation.z,m->pose.orientation.w},
			rclcpp::Time(m->header.stamp));
		}
	);
	twist_=create_subscription<geometry_msgs::msg::TwistStamped>(
		"/robot_ee_twist",q,
		[this](auto m){push(ts_,{
			m->twist.linear.x,m->twist.linear.y,m->twist.linear.z,
			m->twist.angular.x,m->twist.angular.y,m->twist.angular.z},
			rclcpp::Time(m->header.stamp));
		}
	);
	//force/torque
	ft_=create_subscription<std_msgs::msg::Float64MultiArray>("/ur_ft",q,
		[this](auto m){push(fts_,m->data,now());});
}

//destructor
~Logger(){
	if (csv_){
		csv_.flush();
		csv_.close();
	}
	std::ofstream f(dir_/"metadata.json");
	f<<"{\n  \"frames\": "<<count_<<",\n  \"time_origin\": \"first synchronized camera pair\"\n}\n";
}

private:
//push timestamp & data at the moment when the image is captured.
void push(std::deque<S>&q,const std::vector<double>&v,const rclcpp::Time&t){
	std::lock_guard<std::mutex> l(mu_);
	q.push_back({t,v});
	while (q.size()>2000)
		q.pop_front();
}

std::vector<double> near(const std::deque<S>&q,const rclcpp::Time&t,size_t n){
	std::vector<double>x(n,NAN);
	if (q.empty())
		return x;
	
	auto i=std::min_element(q.begin(),q.end(),
		[&](auto&a,auto&b){
			return std::abs((a.t-t).seconds())<std::abs((b.t-t).seconds());
		}
	);
	
	if (std::abs((i->t-t).seconds())>age_ || i->v.size()<n)
		return x;
	
	return {i->v.begin(),i->v.begin()+n};
}

std::string id(uint64_t n){
	std::ostringstream o;
	o<<std::setw(10)<<std::setfill('0')<<n;
	return o.str();
}

void vec(const std::vector<double>&v){
	for (double x:v)
		csv_<<x<<',';
}

void pair(const cam_pkg::msg::SynchronizedImages::SharedPtr&m){
	std::lock_guard<std::mutex>l(mu_);
	rclcpp::Time t(m->header.stamp);
	if (!started_){
		t0_=t;
		started_=true;
	}
	
	auto a=near(qgs_,t,6),b=near(grs_,t,1),c=near(qrs_,t,6),d=near(ps_,t,7),e=near(ts_,t,6),f=near(fts_,t,6);

  	std::string k=id(m->frame_index), ext1=m->source=="realsense"?".jpg":".png", ext2=m->source=="realsense"?".png":".png";
	fs::path p1=fs::path("images/image1")/(k+ext1), p2=fs::path("images/image2")/(k+ext2);
  	auto i1=cv_bridge::toCvCopy(m->image1,m->image1.encoding)->image, i2=cv_bridge::toCvCopy(m->image2,m->image2.encoding)->image;
	std::vector<int> jp={cv::IMWRITE_JPEG_QUALITY,quality_};
	
	if (
		!cv::imwrite((dir_/p1).string(),i1,jp) || 
		!cv::imwrite((dir_/p2).string(),i2)
	)
		throw std::runtime_error("Image write failed");
  	
	//write data in csv file.
	csv_<<std::fixed<<std::setprecision(9)<<(t-t0_).seconds()<<','<<m->frame_index<<','<<t.nanoseconds()<<','<<m->source<<','<<m->image1_name<<','<<m->image2_name<<','<<m->synchronization_error_sec<<',';
	vec(a); vec(b); vec(c); vec(d); vec(e); vec(f);
	csv_<<p1.string()<<','<<p2.string()<<'\n';count_++;if(count_%flush_==0)csv_.flush();
}

//header of csv file
void header(){
	csv_<<"time,frame_index,stamp_ns,camera_source,image1_name,image2_name,sync_error_sec,";
	for (int i=0;i<6;i++)
		csv_<<"q_gello_"<<i<<',';csv_<<"gripper_gello,";
	
	for (int i=0;i<6;i++)
		csv_<<"q_robot_"<<i<<',';
	
	csv_<<"ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,fx,fy,fz,tx,ty,tz,image1_path,image2_path\n";
}

//class variables
std::string root_,episode_;
fs::path dir_;
std::ofstream csv_;
std::mutex mu_;
double age_;
int quality_,flush_;
bool started_{false};
rclcpp::Time t0_{0,0,RCL_ROS_TIME};
uint64_t count_{0};
std::deque<S> qgs_,grs_,qrs_,ps_,ts_,fts_;

//subscriber
rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr pair_;
rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr qg_,ft_;
rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gr_;
rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr qr_;
rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_;
rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_;

};//data logger class

int main(int argc,char**argv){
	rclcpp::init(argc,argv);
	rclcpp::spin(std::make_shared<Logger>());
	rclcpp::shutdown();
}
