#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include "cam_pkg/msg/synchronized_images.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace cam_pkg {
namespace {
constexpr std::size_t DOF = 6;
using Values = std::vector<double>;
struct TimedSample {int64_t stamp_ns; Values values;};

bool finitePrefix(const Values & values, std::size_t count)
{
  return values.size() >= count && std::all_of(
    values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count),
    [](double value) {return std::isfinite(value);});
}
}  // namespace

class DataLoggerNode final : public rclcpp::Node
{
public:
  DataLoggerNode() : Node("data_logger_node")
  {
    output_root_ = declare_parameter<std::string>("output_root", "/gello/datasets");
    episode_name_ = declare_parameter<std::string>("episode_name", "episode_000000");
    max_age_sec_ = declare_parameter<double>("max_state_age_sec", 0.050);
    max_samples_ = declare_parameter<int>("maximum_buffer_samples", 4000);
    flush_frames_ = declare_parameter<int>("flush_every_n_frames", 30);
    png_compression_ = declare_parameter<int>("png_compression", 2);
    require_robot_ = declare_parameter<bool>("require_robot", true);
    require_gello_ = declare_parameter<bool>("require_gello", true);
    require_pose_ = declare_parameter<bool>("require_pose", true);
    require_twist_ = declare_parameter<bool>("require_twist", true);
    require_force_ = declare_parameter<bool>("require_force", true);
    if (max_age_sec_ <= 0.0 || max_samples_ < 2 || flush_frames_ < 1 ||
      png_compression_ < 0 || png_compression_ > 9)
    {throw std::invalid_argument("Invalid logger parameters");}

    episode_dir_ = fs::path(output_root_) / episode_name_;
    image1_dir_ = episode_dir_ / "images/image1";
    image2_dir_ = episode_dir_ / "images/image2";
    if (fs::exists(episode_dir_ / "data.csv")) {
      throw std::runtime_error("Episode exists: " + episode_dir_.string());
    }
    fs::create_directories(image1_dir_); fs::create_directories(image2_dir_);
    csv_.open(episode_dir_ / "data.csv", std::ios::out | std::ios::trunc);
    if (!csv_) {throw std::runtime_error("Cannot create data.csv");}
    writeHeader(); csv_.flush();

    const auto qos = rclcpp::SensorDataQoS().keep_last(1000);
    image_sub_ = create_subscription<cam_pkg::msg::SynchronizedImages>(
      "/camera/synchronized_images", rclcpp::QoS(120).reliable(),
      [this](cam_pkg::msg::SynchronizedImages::SharedPtr msg) {record(*msg);});
    robot_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/q_robot", qos, [this](sensor_msgs::msg::JointState::SharedPtr msg) {
        push(robot_, msg->position, validStamp(msg->header.stamp), DOF, "robot");});
    gello_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/q_gello", qos, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        push(gello_, msg->data, now().nanoseconds(), DOF, "gello");});
    gripper_sub_ = create_subscription<std_msgs::msg::Float64>(
      "/gripper_gello", qos, [this](std_msgs::msg::Float64::SharedPtr msg) {
        push(gripper_, {msg->data}, now().nanoseconds(), 1, "gripper");});
    pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "/robot_ee_pose", qos, [this](geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        const auto & p = msg->pose.position; const auto & q = msg->pose.orientation;
        push(pose_, {p.x,p.y,p.z,q.x,q.y,q.z,q.w}, validStamp(msg->header.stamp), 7, "pose");});
    twist_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      "/robot_ee_twist", qos, [this](geometry_msgs::msg::TwistStamped::SharedPtr msg) {
        const auto & l = msg->twist.linear; const auto & a = msg->twist.angular;
        push(twist_, {l.x,l.y,l.z,a.x,a.y,a.z}, validStamp(msg->header.stamp), DOF, "twist");});
    force_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", qos, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        push(force_, msg->data, now().nanoseconds(), DOF, "force");});
    raw_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learned_qdot_raw", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        push(raw_, msg->data, now().nanoseconds(), DOF, "raw action");});
    command_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        push(command_, msg->data, now().nanoseconds(), DOF, "command");});
    uncertainty_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/learning_uncertainty", 10, [this](std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        push(uncertainty_, msg->data, now().nanoseconds(), DOF, "uncertainty");});
    RCLCPP_INFO(get_logger(), "Recording synchronized episode: %s", episode_dir_.c_str());
  }

  ~DataLoggerNode() override
  {
    if (csv_) {csv_.flush(); csv_.close();}
    writeMetadata();
  }

private:
  int64_t validStamp(const builtin_interfaces::msg::Time & stamp) const
  {
    const int64_t ns = rclcpp::Time(stamp).nanoseconds();
    return ns > 0 ? ns : now().nanoseconds();
  }

  void push(std::deque<TimedSample> & queue, const Values & values, int64_t stamp_ns,
    std::size_t count, const char * stream)
  {
    if (stamp_ns <= 0 || !finitePrefix(values, count)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Rejected invalid %s sample", stream);
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    queue.push_back({stamp_ns, Values(values.begin(), values.begin() + count)});
    while (queue.size() > static_cast<std::size_t>(max_samples_)) {queue.pop_front();}
  }

  bool nearest(const std::deque<TimedSample> & queue, int64_t target_ns,
    std::size_t count, Values & output, double & age_sec) const
  {
    if (queue.empty()) {return false;}
    const auto it = std::min_element(queue.begin(), queue.end(),
      [target_ns](const TimedSample & a, const TimedSample & b) {
        return std::llabs(a.stamp_ns-target_ns) < std::llabs(b.stamp_ns-target_ns);
	});
    age_sec = std::abs(static_cast<double>(it->stamp_ns-target_ns)) * 1.0e-9;
    if (age_sec > max_age_sec_ || !finitePrefix(it->values, count)) {return false;}
    output.assign(it->values.begin(), it->values.begin() + count); return true;
  }

  static Values missing(std::size_t count)
  {
	return Values(count, std::numeric_limits<double>::quiet_NaN());
  }

  void record(const cam_pkg::msg::SynchronizedImages & msg)
  {
    const int64_t stamp_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
    if (stamp_ns <= 0) {++dropped_; return;}
    Values robot, gello, gripper, pose, twist, force, raw, command, uncertainty;
    double robot_age=0.0, gello_age=0.0, pose_age=0.0, twist_age=0.0, force_age=0.0, unused=0.0;
    bool robot_ok, gello_ok, pose_ok, twist_ok, force_ok;

    {
      std::lock_guard<std::mutex> lock(mutex_);
      robot_ok=nearest(robot_,stamp_ns,DOF,robot,robot_age);
      gello_ok=nearest(gello_,stamp_ns,DOF,gello,gello_age);
      pose_ok=nearest(pose_,stamp_ns,7,pose,pose_age);
      twist_ok=nearest(twist_,stamp_ns,DOF,twist,twist_age);
      force_ok=nearest(force_,stamp_ns,DOF,force,force_age);
      if(!nearest(gripper_,stamp_ns,1,gripper,unused))
		gripper=missing(1);
      if(!nearest(raw_,stamp_ns,DOF,raw,unused))
	  	raw=missing(DOF);
      if(!nearest(command_,stamp_ns,DOF,command,unused))
	  	command=missing(DOF);
      if(!nearest(uncertainty_,stamp_ns,DOF,uncertainty,unused))
	  	uncertainty=missing(DOF);
    }

    if ((require_robot_&&!robot_ok)||(require_gello_&&!gello_ok)||(require_pose_&&!pose_ok)||
      (require_twist_&&!twist_ok)||(require_force_&&!force_ok)) {
      ++dropped_;
      RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,
        "Dropped image: robot=%d gello=%d pose=%d twist=%d force=%d",
        robot_ok,gello_ok,pose_ok,twist_ok,force_ok); 
	  return;
    }
    if(!robot_ok)
		robot=missing(DOF); if(!gello_ok)gello=missing(DOF);
    if(!pose_ok)
		pose=missing(7); 
	if(!twist_ok)
		twist=missing(DOF); 
	if(!force_ok)
		force=missing(DOF);

    try {
      const std::string index=padded(frame_count_);
      const fs::path rel1=fs::path("images/image1")/(index+".png");
      const fs::path rel2=fs::path("images/image2")/(index+".png");
      const cv::Mat image1=cv_bridge::toCvCopy(msg.image1,msg.image1.encoding)->image;
      const cv::Mat image2=cv_bridge::toCvCopy(msg.image2,msg.image2.encoding)->image;
      const std::vector<int> options={cv::IMWRITE_PNG_COMPRESSION,png_compression_};
      if(image1.empty()||image2.empty()||!cv::imwrite((episode_dir_/rel1).string(),image1,options)||
        !cv::imwrite((episode_dir_/rel2).string(),image2,options)) 
		throw std::runtime_error("image write failed");
      if(!started_){
		first_stamp_ns_=stamp_ns;started_=true;
	  }
      csv_<<std::fixed<<std::setprecision(9)<<double(stamp_ns-first_stamp_ns_)*1e-9<<','
          <<frame_count_<<','<<stamp_ns<<','<<msg.source<<','<<msg.image1_name<<','<<msg.image2_name<<','
          <<msg.synchronization_error_sec<<','<<robot_age<<','<<gello_age<<','<<pose_age<<','<<twist_age<<','<<force_age<<',';
      
	  write(gello);write(gripper);write(robot);write(pose);write(twist);write(force);write(raw);write(command);write(uncertainty);
      csv_<<rel1.string()<<','<<rel2.string()<<'\n';
      if(!csv_) 
	  	throw std::runtime_error("CSV write failed");
      ++frame_count_; 
	  if(frame_count_%static_cast<uint64_t>(flush_frames_)==0)
	  	csv_.flush();
    } catch(const std::exception & e){
		++dropped_;
		RCLCPP_ERROR(get_logger(),"Logging failed: %s",e.what());
	}
  }

  void write(const Values & values){
	for(double value:values)
		csv_<<value<<',';
  }
  
  static std::string padded(uint64_t value){
	std::ostringstream s;
	s<<std::setw(10)<<std::setfill('0')<<value;
	return s.str();
  }
  
  void writeHeader(){
    csv_<<"time,frame_index,stamp_ns,camera_source,image1_name,image2_name,sync_error_sec,"
      "robot_age_sec,gello_age_sec,pose_age_sec,twist_age_sec,force_age_sec,";
    for(size_t i=0;i<DOF;++i)
		csv_<<"q_gello_"<<i<<','; csv_<<"gripper_gello,";
    for(size_t i=0;i<DOF;++i)
		csv_<<"q_robot_"<<i<<',';
    csv_<<"ee_x,ee_y,ee_z,ee_qx,ee_qy,ee_qz,ee_qw,ee_vx,ee_vy,ee_vz,ee_wx,ee_wy,ee_wz,fx,fy,fz,tx,ty,tz,";
    for(size_t i=0;i<DOF;++i)
		csv_<<"learned_qdot_raw_"<<i<<',';
    for(size_t i=0;i<DOF;++i)
		csv_<<"robot_qdot_cmd_"<<i<<',';
    for(size_t i=0;i<DOF;++i)
		csv_<<"learning_uncertainty_"<<i<<',';
    csv_<<"image1_path,image2_path\n";
  }

  void writeMetadata()const{
	std::ofstream f(episode_dir_/"metadata.json");
	if (f)
		f<<"{\n  \"frames\": "<<frame_count_<<",\n  \"dropped_frames\": "<<dropped_<<",\n  \"max_state_age_sec\": "<<max_age_sec_<<"\n}\n";
  }

  std::string output_root_,episode_name_;fs::path episode_dir_,image1_dir_,image2_dir_;
  double max_age_sec_{0.05};int max_samples_{4000},flush_frames_{30},png_compression_{2};
  bool require_robot_{true},require_gello_{true},require_pose_{true},require_twist_{true},require_force_{true};
  std::ofstream csv_;mutable std::mutex mutex_;bool started_{false};int64_t first_stamp_ns_{0};uint64_t frame_count_{0},dropped_{0};
  std::deque<TimedSample> robot_,gello_,gripper_,pose_,twist_,force_,raw_,command_,uncertainty_;
  rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr robot_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr gello_sub_,force_sub_,raw_sub_,command_sub_,uncertainty_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gripper_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_sub_;
};
}  // namespace cam_pkg

int main(int argc,char ** argv){
	rclcpp::init(argc,argv);
	rclcpp::spin(std::make_shared<cam_pkg::DataLoggerNode>());
	rclcpp::shutdown();
	return 0;
}
