#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <ur_rtde/rtde_control_interface.h>
#include <ur_rtde/rtde_receive_interface.h>
#include "ur_pkg/robot/ur_custom.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ur_pkg {
namespace {
constexpr size_t kDof=6;
constexpr double kPi=3.14159265358979323846;
using Joints=std::array<double,kDof>;
using Clock=std::chrono::steady_clock;
Joints toArray(const std::vector<double>& v,const std::string& name){
  if(v.size()!=kDof)throw std::invalid_argument(name+" needs six entries");
  Joints a{};std::copy(v.begin(),v.end(),a.begin());return a;
}
bool finite(const Joints& a){return std::all_of(a.begin(),a.end(),[](double x){return std::isfinite(x);});}
double maxDiff(const std::vector<double>& q,const Joints& goal){
  double e=0;for(size_t i=0;i<kDof;++i)e=std::max(e,std::abs(q[i]-goal[i]));return e;
}
Eigen::VectorXd pose7(const Eigen::VectorXd& p){
  if(p.size()!=6)throw std::runtime_error("URCustom pose6 size != 6");
  Eigen::Vector3d r=p.tail<3>();Eigen::Quaterniond quat=Eigen::Quaterniond::Identity();
  if(r.norm()>1e-12)quat=Eigen::Quaterniond(Eigen::AngleAxisd(r.norm(),r.normalized()));
  quat.normalize();Eigen::VectorXd out(7);
  out<<p(0),p(1),p(2),quat.w(),quat.x(),quat.y(),quat.z();return out;
}
}

// Original fourth-order Butterworth force filter, retained for /ur_ft.
class ButterworthLowPass {
public:
  ButterworthLowPass(double cutoff,double rate){
    if(!(std::isfinite(cutoff)&&std::isfinite(rate)&&cutoff>0&&rate>0&&cutoff<rate/2))
      throw std::invalid_argument("Invalid Butterworth filter frequency");
    double k=std::tan(kPi*cutoff/rate);
    constexpr double qs[2]={0.54119610,1.30656296};
    for(size_t i=0;i<2;++i){double d=1+k/qs[i]+k*k;auto& s=sections_[i];
      s.b0=k*k/d;s.b1=2*s.b0;s.b2=s.b0;s.a1=2*(k*k-1)/d;s.a2=(1-k/qs[i]+k*k)/d;}
  }
  double process(double x){for(auto& s:sections_){double y=s.b0*x+s.z1;s.z1=s.b1*x-s.a1*y+s.z2;
      s.z2=s.b2*x-s.a2*y;x=y;}return x;}
private:
  struct Section{double b0{},b1{},b2{},a1{},a2{},z1{},z2{};};
  std::array<Section,2> sections_{};
};

class URDriverNode final:public rclcpp::Node {
public:
  URDriverNode():Node("ur_driver_node"),filters_{
    ButterworthLowPass(20,500),ButterworthLowPass(20,500),ButterworthLowPass(20,500),
    ButterworthLowPass(20,500),ButterworthLowPass(20,500),ButterworthLowPass(20,500)}{
    parameters();validate();interfaces();connect();
    // Startup is always disabled. Never start speedJ merely because RTDE connected.
    if(start_enabled_)RCLCPP_WARN(get_logger(),"start_enabled ignored: explicit enable required");
    // A true startup flag requests exactly one exclusive moveJ, NOT IBVS warm-up.
    if(move_to_initial_on_start_){
      startup_pending_=true;
      RCLCPP_WARN(get_logger(),"Startup moveJ requested to init_joints; speedJ remains disabled");
    }
    timer_=create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0/rtde_frequency_hz_)),std::bind(&URDriverNode::tick,this));
    status(startup_pending_?"INITIAL_MOVE_REQUESTED_DISABLED":"INITIALIZED_DISABLED");
    publishEnabled();publishMode();
    RCLCPP_WARN(get_logger(),"RTDE connected to %s; motion mode DISABLED",robot_ip_.c_str());
  }
  ~URDriverNode() override {
    // Only one executor callback issues RTDE motion calls during operation.
    try{
      if(control_&&control_->isConnected()){
        if(mode_==Mode::Velocity)control_->speedStop(speedj_acceleration_);
        if((mode_==Mode::Warmup||mode_==Mode::WarmupStopping)&&warmup_move_started_)
          control_->stopJ(warmup_acceleration_);
        if((mode_==Mode::Initializing||mode_==Mode::InitialStopping)&&initial_move_started_)
          control_->stopJ(initial_acceleration_);
        control_->stopScript();control_->disconnect();
      }
      if(receive_)receive_->disconnect();
    }catch(const std::exception& e){RCLCPP_ERROR(get_logger(),"Shutdown: %s",e.what());}
  }
private:
  enum class Mode{Disabled,Velocity,Initializing,InitialStopping,Warmup,WarmupStopping};
  enum class Phase{ToInitial,Explore,Return};
  void parameters(){
    robot_ip_=declare_parameter<std::string>("robot_ip","192.168.58.1");
    rtde_frequency_hz_=declare_parameter<double>("rtde_frequency_hz",500.0);
    command_timeout_sec_=declare_parameter<double>("command_timeout_sec",0.25);
    speedj_acceleration_=declare_parameter<double>("speedj_acceleration",0.50);
    maximum_joint_velocity_=toArray(declare_parameter<std::vector<double>>(
      "maximum_joint_velocity",{0.10,0.10,0.10,0.15,0.15,0.15}),"maximum_joint_velocity");
    synchronize_with_filter_=declare_parameter<bool>("synchronize_with_filter",true);
    require_fresh_command_before_enable_=declare_parameter<bool>("require_fresh_command_before_enable",true);
    filter_arm_timeout_sec_=declare_parameter<double>("filter_arm_timeout_sec",0.50);
    enable_singularity_protection_=declare_parameter<bool>("enable_singularity_protection",false);
    singularity_slow_threshold_=declare_parameter<double>("singularity_slow_threshold",0.020);
    singularity_stop_threshold_=declare_parameter<double>("singularity_stop_threshold",0.018);
    start_enabled_=declare_parameter<bool>("start_enabled",false);
    move_to_initial_on_start_=declare_parameter<bool>("move_to_initial_on_start",false);
    // Preserve legacy parameter names for existing YAML files.
    initial_speed_=declare_parameter<double>("initial_move_speed",0.20);
    initial_acceleration_=declare_parameter<double>("initial_move_acceleration",0.30);
    initial_tolerance_=declare_parameter<double>("initial_move_tolerance",0.01);
    initial_joints_=toArray(declare_parameter<std::vector<double>>(
      "init_joints",{3.15,0.0,0.0,-1.571,-4.722,1.573}),"init_joints");
    initial_timeout_=declare_parameter<double>("initial_move_timeout_sec",120.0);
    warmup_allowed_=declare_parameter<bool>("warmup_allowed",false);
    warmup_initial_=toArray(declare_parameter<std::vector<double>>(
      "warmup_initial_joints",{-1.571,-0.69,-1.396,4.48,-3.49,-2.1}),"warmup_initial_joints");
    warmup_range_deg_=declare_parameter<double>("warmup_range_deg",10.0);
    warmup_duration_sec_=declare_parameter<double>("warmup_duration_sec",20.0);
    warmup_speed_=declare_parameter<double>("warmup_movej_speed",0.10);
    warmup_acceleration_=declare_parameter<double>("warmup_movej_acceleration",0.20);
    warmup_tolerance_=declare_parameter<double>("warmup_tolerance_rad",0.01);
    warmup_seed_=declare_parameter<int>("warmup_random_seed",42);
    warmup_initial_timeout_=declare_parameter<double>("warmup_initial_timeout_sec",120.0);
    warmup_leg_timeout_=declare_parameter<double>("warmup_random_leg_timeout_sec",30.0);
    warmup_return_timeout_=declare_parameter<double>("warmup_return_timeout_sec",120.0);
    settle_sec_=declare_parameter<double>("warmup_settle_sec",0.5);
    stationary_threshold_=declare_parameter<double>("warmup_stationary_velocity_rad_s",0.02);
  }
  void validate(){
    auto pos=[](double x,const char* n){if(!std::isfinite(x)||x<=0)throw std::invalid_argument(n);};
    for(auto v:std::vector<std::pair<double,const char*>>{{rtde_frequency_hz_,"rtde_frequency_hz"},
      {command_timeout_sec_,"command_timeout_sec"},{speedj_acceleration_,"speedj_acceleration"},
      {filter_arm_timeout_sec_,"filter_arm_timeout_sec"},{initial_speed_,"initial_move_speed"},
      {initial_acceleration_,"initial_move_acceleration"},{initial_tolerance_,"initial_move_tolerance"},
      {initial_timeout_,"initial_move_timeout_sec"},{warmup_speed_,"warmup_movej_speed"},
      {warmup_acceleration_,"warmup_movej_acceleration"},{warmup_tolerance_,"warmup_tolerance_rad"},
      {warmup_duration_sec_,"warmup_duration_sec"},{warmup_initial_timeout_,"warmup_initial_timeout_sec"},
      {warmup_leg_timeout_,"warmup_random_leg_timeout_sec"},{warmup_return_timeout_,"warmup_return_timeout_sec"},
      {settle_sec_,"warmup_settle_sec"},{stationary_threshold_,"warmup_stationary_velocity_rad_s"}})
      pos(v.first,v.second);
    if(!finite(initial_joints_)||!finite(warmup_initial_)||!finite(maximum_joint_velocity_)||
       std::any_of(maximum_joint_velocity_.begin(),maximum_joint_velocity_.end(),[](double v){return v<=0;}))
      throw std::invalid_argument("Nonfinite joints or invalid velocity limits");
    if(!std::isfinite(warmup_range_deg_)||warmup_range_deg_<=0||warmup_range_deg_>30||
       warmup_duration_sec_<10||warmup_duration_sec_>90)
      throw std::invalid_argument("warmup_range_deg must be (0,30], duration [10,90]");
    if(enable_singularity_protection_&&!(singularity_slow_threshold_>singularity_stop_threshold_&&
       singularity_stop_threshold_>=0))throw std::invalid_argument("Singularity thresholds inconsistent");
  }
  void interfaces(){
    qpub_=create_publisher<sensor_msgs::msg::JointState>("/q_robot",rclcpp::SensorDataQoS());
    posepub_=create_publisher<geometry_msgs::msg::PoseStamped>("/robot_ee_pose",10);
    twistpub_=create_publisher<geometry_msgs::msg::TwistStamped>("/robot_ee_twist",10);
    ftpub_=create_publisher<std_msgs::msg::Float64MultiArray>("/ur_ft",rclcpp::SensorDataQoS());
    manipub_=create_publisher<std_msgs::msg::Float64>("/ur_manipulability",10);
    enabledpub_=create_publisher<std_msgs::msg::Bool>("/ur_driver/enabled",10);
    statuspub_=create_publisher<std_msgs::msg::String>("/ur_driver/status",10);
    modepub_=create_publisher<std_msgs::msg::String>("/ur_driver/motion_mode",10);
    qsub_=create_subscription<std_msgs::msg::Float64MultiArray>("/robot_qdot_cmd",10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr m){
        // Ignore competing commands while moveJ owns the robot. Do not arm from old zeros.
        if(mode_!=Mode::Velocity&&mode_!=Mode::Disabled)return;
        if(startup_pending_||warmup_requested_)return;
        if(m->data.size()!=kDof){fault("Invalid qdot length");return;}
        Joints c{};for(size_t i=0;i<kDof;++i){if(!std::isfinite(m->data[i])){
          fault("Nonfinite qdot");return;}
          c[i]=std::clamp(m->data[i],-maximum_joint_velocity_[i],maximum_joint_velocity_[i]);}
        command_=c;have_command_=true;command_time_=Clock::now();
      });
    enablesub_=create_subscription<std_msgs::msg::Bool>("/ur_driver/enable",10,
      [this](const std_msgs::msg::Bool::SharedPtr m){setEnabled(m->data);});
    filtersub_=create_subscription<std_msgs::msg::Bool>("/learning_controller/armed",10,
      [this](const std_msgs::msg::Bool::SharedPtr m){if(!synchronize_with_filter_)return;
        filter_armed_=m->data;filter_time_=Clock::now();
        if(!filter_armed_)requestDisable("FILTER_DISARMED");});
    stopsub_=create_subscription<std_msgs::msg::Bool>("/ur_driver/software_stop",10,
      [this](const std_msgs::msg::Bool::SharedPtr m){if(m->data)fault("External software stop");});
    enable_srv_=create_service<std_srvs::srv::SetBool>("/ur_driver/set_enabled",
      [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> req,
             std::shared_ptr<std_srvs::srv::SetBool::Response> res){
        res->success=setEnabled(req->data);res->message=res->success?
          (req->data?"Driver enabled":"Driver disable requested"):
          "Enable rejected; see /ur_driver/status";});
    warmup_srv_=create_service<std_srvs::srv::Trigger>("/ur_driver/start_ibvs_warmup",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res){
        if(!warmup_allowed_||startup_pending_||warmup_requested_||mode_!=Mode::Disabled||
           software_stop_||enabled_||!control_->isConnected()||!receive_->isConnected()||!stationary_){
          res->success=false;res->message="Warm-up rejected: disabled mode, stationary state, connection or stop gate";return;}
        // The timer alone owns RTDEControlInterface; this callback only requests a transition.
        have_command_=false;filter_armed_=false;warmup_rng_.seed(static_cast<unsigned>(warmup_seed_));
        phase_=Phase::ToInitial;warmup_requested_=true;abort_requested_=false;
        res->success=true;res->message="Warm-up requested; timer will start moveJ";
        status("IBVS_WARMUP_REQUESTED");});
    abort_srv_=create_service<std_srvs::srv::Trigger>("/ur_driver/abort_ibvs_warmup",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res){
        res->success=warmup_requested_||mode_==Mode::Warmup||mode_==Mode::WarmupStopping;
        if(res->success)abort_requested_=true;
        res->message=res->success?"Abort requested":"No warm-up active";});
    reset_srv_=create_service<std_srvs::srv::Trigger>("/ur_driver/reset_software_stop",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res){
        if(mode_!=Mode::Disabled||!stationary_||warmup_requested_||startup_pending_){
          res->success=false;res->message="Must be disabled and stationary";return;}
        software_stop_=false;have_command_=false;enabled_=false;
        res->success=true;res->message="Software stop reset; driver remains disabled";
        status("SOFTWARE_STOP_RESET_DISABLED");});
  }
  void connect(){
    control_=std::make_unique<ur_rtde::RTDEControlInterface>(robot_ip_,rtde_frequency_hz_);
    receive_=std::make_unique<ur_rtde::RTDEReceiveInterface>(robot_ip_,rtde_frequency_hz_);
    if(!control_->isConnected()||!receive_->isConnected())throw std::runtime_error("RTDE not connected");
  }
  bool fresh()const{return have_command_&&std::chrono::duration<double>(Clock::now()-command_time_).count()<=command_timeout_sec_;}
  bool filterFresh()const{return !synchronize_with_filter_||(filter_armed_&&
    std::chrono::duration<double>(Clock::now()-filter_time_).count()<=filter_arm_timeout_sec_);}
  bool setEnabled(bool value){
    if(!value){requestDisable("SERVICE_DISABLED");return true;}
    if(mode_!=Mode::Disabled||startup_pending_||warmup_requested_||software_stop_||!stationary_||
       !filterFresh()||(require_fresh_command_before_enable_&&!fresh())){
      status("ENABLE_REJECTED");return false;}
    enabled_=true;mode_=Mode::Velocity;last_speed_active_=false;status("SERVICE_ENABLED");return true;
  }
  void requestDisable(const std::string& reason){
    enabled_=false;have_command_=false;
    if(mode_==Mode::Initializing||mode_==Mode::InitialStopping){initial_abort_=true;status(reason);return;}
    if(mode_==Mode::Warmup||mode_==Mode::WarmupStopping){abort_requested_=true;status(reason);return;}
    if(mode_==Mode::Velocity)stop_velocity_requested_=true;
    status(reason);
  }
  void fault(const std::string& why){
    if(!software_stop_)RCLCPP_ERROR(get_logger(),"SOFTWARE STOP: %s",why.c_str());
    software_stop_=true;enabled_=false;have_command_=false;warmup_requested_=false;startup_pending_=false;
    if(mode_==Mode::Velocity)stop_velocity_requested_=true;
    if(mode_==Mode::Initializing||mode_==Mode::InitialStopping)initial_abort_=true;
    if(mode_==Mode::Warmup||mode_==Mode::WarmupStopping)abort_requested_=true;
    status("SOFTWARE_STOP_LATCHED: "+why);
  }
  void stopVelocity(){
    // Stop speed mode exactly once, never by streaming zeros while disabled.
    if(last_speed_active_){control_->speedStop(speedj_acceleration_);last_speed_active_=false;}
    mode_=Mode::Disabled;enabled_=false;stop_velocity_requested_=false;
    status("VELOCITY_STOPPED_DISABLED");
  }
  void stopInitial(bool aborted){
    // stopJ only when an asynchronous moveJ was actually issued.
    if(initial_move_started_)control_->stopJ(initial_acceleration_);
    initial_move_started_=false;startup_pending_=false;
    mode_=Mode::InitialStopping;initial_stopping_aborted_=aborted;
    settle_begin_=Clock::now();status("INITIAL_MOVE_STOPPING");
  }
  void initialize(const std::vector<double>& q,const std::vector<double>& qd){
    const auto t=Clock::now();
    if(initial_abort_||software_stop_){stopInitial(true);return;}
    if(!initial_move_started_){
      if(!stationary_){fault("Robot moving before initial move");return;}
      if(maxDiff(q,initial_joints_)<initial_tolerance_){
        stopInitial(false);return;}
      // moveJ owns RTDE motion exclusively; no speedJ until fully settled.
      if(!control_->moveJ(std::vector<double>(initial_joints_.begin(),initial_joints_.end()),
                          initial_speed_,initial_acceleration_,true))
        throw std::runtime_error("Initial moveJ rejected");
      initial_move_started_=true;initial_begin_=t;status("INITIAL_MOVE_RUNNING");return;
    }
    double velocity=0;for(size_t i=0;i<kDof;++i)velocity=std::max(velocity,std::abs(qd[i]));
    if(maxDiff(q,initial_joints_)<initial_tolerance_&&velocity<stationary_threshold_){
      stopInitial(false);return;}
    if(std::chrono::duration<double>(t-initial_begin_).count()>initial_timeout_)
      throw std::runtime_error("Initial moveJ timeout");
  }
  void stopWarmup(bool aborted){
    // stopJ is used only when an asynchronous moveJ was actually issued.
    if(warmup_move_started_)control_->stopJ(warmup_acceleration_);
    warmup_move_started_=false;warmup_requested_=false;abort_requested_=false;
    mode_=Mode::WarmupStopping;stop_warmup_aborted_=aborted;
    settle_begin_=Clock::now();status("IBVS_WARMUP_STOPPING");
  }
  void startLeg(const Joints& goal){
    warmup_goal_=goal;warmup_leg_begin_=Clock::now();
    if(!control_->moveJ(std::vector<double>(goal.begin(),goal.end()),
        warmup_speed_,warmup_acceleration_,true))throw std::runtime_error("moveJ rejected");
    warmup_move_started_=true;
  }
  void warmup(const std::vector<double>& q,const std::vector<double>& qd){
    const auto t=Clock::now();
    if(abort_requested_||software_stop_){stopWarmup(true);return;}
    if(phase_==Phase::Explore&&
       std::chrono::duration<double>(t-warmup_begin_).count()>=warmup_duration_sec_){
      // End the current asynchronous leg before issuing the return moveJ.
      if(warmup_move_started_)control_->stopJ(warmup_acceleration_);
      warmup_move_started_=false;phase_=Phase::Return;
      settle_begin_=t;return_pending_=true;status("IBVS_WARMUP_RETURNING");return;
    }
    if(return_pending_){
      if(!stationary_||std::chrono::duration<double>(t-settle_begin_).count()<settle_sec_)return;
      return_pending_=false;
    }
    if(!warmup_move_started_){
      Joints goal=warmup_initial_;
      if(phase_==Phase::Explore){std::uniform_real_distribution<double> d(
          -warmup_range_deg_*kPi/180,warmup_range_deg_*kPi/180);
        for(auto& x:goal)x+=d(warmup_rng_);}
      startLeg(goal);return;
    }
    double error=maxDiff(q,warmup_goal_);
    double velocity=0;for(double v:qd)velocity=std::max(velocity,std::abs(v));
    double elapsed=std::chrono::duration<double>(t-warmup_leg_begin_).count();
    RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),1000,
      "Warm-up phase=%d elapsed=%.1f error=%.4f velocity=%.4f",
      static_cast<int>(phase_),elapsed,error,velocity);
    if(error<warmup_tolerance_&&velocity<stationary_threshold_&&elapsed>0.2){
      warmup_move_started_=false;
      if(phase_==Phase::ToInitial){phase_=Phase::Explore;warmup_begin_=t;
        status("IBVS_WARMUP_EXPLORING");}
      else if(phase_==Phase::Return)stopWarmup(false);
      return;
    }
    double limit=phase_==Phase::ToInitial?warmup_initial_timeout_:
      (phase_==Phase::Return?warmup_return_timeout_:warmup_leg_timeout_);
    if(elapsed>limit)throw std::runtime_error("moveJ timeout phase="+
      std::to_string(static_cast<int>(phase_))+" error="+std::to_string(error));
  }
  double manipulability(const Eigen::MatrixXd& j)const{
    if(j.rows()!=6||j.cols()!=6||!j.allFinite())return 0;
    double d=(j.transpose()*j).determinant();return std::isfinite(d)?std::sqrt(std::max(0.0,d)):0;
  }
  void publishState(const std::vector<double>& q,const std::vector<double>& qd){
    auto stamp=now();sensor_msgs::msg::JointState msg;msg.header.stamp=stamp;msg.header.frame_id="base";
    msg.name={"shoulder_pan_joint","shoulder_lift_joint","elbow_joint",
      "wrist_1_joint","wrist_2_joint","wrist_3_joint"};msg.position=q;msg.velocity=qd;qpub_->publish(msg);
    Eigen::VectorXd qe(6);for(size_t i=0;i<6;++i)qe(i)=q[i];
    model_.cal_poseAll(qe);Eigen::VectorXd p=pose7(model_.pose6);
    model_.cal_jacobian(qe);manip_=manipulability(model_.J);
    geometry_msgs::msg::PoseStamped pose;pose.header=msg.header;
    pose.pose.position.x=p(0);pose.pose.position.y=p(1);pose.pose.position.z=p(2);
    pose.pose.orientation.w=p(3);pose.pose.orientation.x=p(4);
    pose.pose.orientation.y=p(5);pose.pose.orientation.z=p(6);posepub_->publish(pose);
    geometry_msgs::msg::TwistStamped twist;twist.header=msg.header;
    if(have_pose_){double dt=(stamp-previous_time_).seconds();
      if(dt>1e-5&&dt<0.1){Eigen::Vector3d linear=(p.head<3>()-previous_pose_.head<3>())/dt;
        twist.twist.linear.x=linear.x();twist.twist.linear.y=linear.y();twist.twist.linear.z=linear.z();
        Eigen::Quaterniond a(previous_pose_(3),previous_pose_(4),previous_pose_(5),previous_pose_(6));
        Eigen::Quaterniond b(p(3),p(4),p(5),p(6));a.normalize();b.normalize();
        Eigen::Quaterniond delta=b*a.conjugate();if(delta.w()<0)delta.coeffs()*=-1;
        Eigen::AngleAxisd axis(delta);Eigen::Vector3d w=axis.axis()*axis.angle()/dt;
        twist.twist.angular.x=w.x();twist.twist.angular.y=w.y();twist.twist.angular.z=w.z();}}
    previous_pose_=p;previous_time_=stamp;have_pose_=true;twistpub_->publish(twist);
    std_msgs::msg::Float64 mm;mm.data=manip_;manipub_->publish(mm);
    auto force=receive_->getActualTCPForce();if(force.size()>=6){
      std_msgs::msg::Float64MultiArray f;for(size_t i=0;i<6;++i)
        f.data.push_back(filters_[i].process(force[i]));ftpub_->publish(f);}
  }
  void tick(){
    try{
      if(!control_->isConnected()||!receive_->isConnected())throw std::runtime_error("RTDE disconnected");
      auto q=receive_->getActualQ(),qd=receive_->getActualQd();
      if(q.size()<6||qd.size()<6)throw std::runtime_error("Invalid joint state size");
      stationary_=std::all_of(qd.begin(),qd.begin()+6,[this](double v){
        return std::isfinite(v)&&std::abs(v)<stationary_threshold_;});
      publishState(q,qd);
      if(mode_==Mode::Velocity){
        if(stop_velocity_requested_||software_stop_||!enabled_||!filterFresh()||!fresh()){
          if(enabled_&&!fresh())fault("Velocity command watchdog timeout");
          stopVelocity();
        }else{
          double scale=1.0;
          if(enable_singularity_protection_){
            if(!std::isfinite(manip_)||manip_<=singularity_stop_threshold_){
              fault("Singularity threshold");stopVelocity();publishEnabled();publishMode();return;}
            if(manip_<singularity_slow_threshold_)scale=std::clamp(
              (manip_-singularity_stop_threshold_)/
              (singularity_slow_threshold_-singularity_stop_threshold_),0.0,1.0);}
          Joints cmd=command_;for(auto& v:cmd)v*=scale;
          if(!control_->speedJ(std::vector<double>(cmd.begin(),cmd.end()),
             speedj_acceleration_,1.0/rtde_frequency_hz_))throw std::runtime_error("speedJ rejected");
          last_speed_active_=true;
        }
      }else if(mode_==Mode::Disabled){
        // DISABLED sends no speedJ, including no continuous zero-speed commands.
        if(startup_pending_){
          if(software_stop_){startup_pending_=false;}
          else if(!stationary_){fault("Robot moving before startup positioning");}
          else{mode_=Mode::Initializing;initial_move_started_=false;
            have_command_=false;filter_armed_=false;status("INITIAL_MOVE_TO_CONFIG");}
        }else if(warmup_requested_){
          if(abort_requested_){warmup_requested_=false;abort_requested_=false;status("IBVS_WARMUP_ABORTED_DISABLED");}
          else if(!stationary_){fault("Robot moving before warm-up");}
          else{mode_=Mode::Warmup;phase_=Phase::ToInitial;warmup_move_started_=false;
            return_pending_=false;status("IBVS_WARMUP_TO_INITIAL");}
        }
      }else if(mode_==Mode::Initializing){initialize(q,qd);}
      else if(mode_==Mode::InitialStopping){
        if(stationary_&&std::chrono::duration<double>(Clock::now()-settle_begin_).count()>=settle_sec_){
          mode_=Mode::Disabled;have_command_=false;filter_armed_=false;
          status(initial_stopping_aborted_?"INITIAL_MOVE_ABORTED_DISABLED":"INITIAL_MOVE_COMPLETE_DISABLED");}
      }else if(mode_==Mode::Warmup){warmup(q,qd);}
      else if(mode_==Mode::WarmupStopping){
        if(stationary_&&std::chrono::duration<double>(Clock::now()-settle_begin_).count()>=settle_sec_){
          mode_=Mode::Disabled;warmup_requested_=false;have_command_=false;
          status(stop_warmup_aborted_?"IBVS_WARMUP_ABORTED_DISABLED":"IBVS_WARMUP_COMPLETE_DISABLED");}
      }
    }catch(const std::exception& e){
      auto old=mode_;fault(std::string("RTDE cycle: ")+e.what());
      try{
        if(old==Mode::Initializing||old==Mode::InitialStopping)stopInitial(true);
        else if(old==Mode::Warmup||old==Mode::WarmupStopping)stopWarmup(true);
        else if(old==Mode::Velocity)stopVelocity();
      }catch(const std::exception& stop_e){RCLCPP_ERROR(get_logger(),"Stop failed: %s",stop_e.what());}
    }
    publishEnabled();publishMode();
  }
  void status(const std::string& text){std_msgs::msg::String m;m.data=text;statuspub_->publish(m);}
  void publishEnabled(){std_msgs::msg::Bool m;m.data=enabled_&&!software_stop_&&mode_==Mode::Velocity;
    enabledpub_->publish(m);}
  void publishMode(){std_msgs::msg::String m;
    m.data=mode_==Mode::Disabled?"DISABLED":mode_==Mode::Velocity?"VELOCITY":
      mode_==Mode::Initializing?"INITIALIZING":mode_==Mode::InitialStopping?"INITIAL_STOPPING":
      mode_==Mode::Warmup?"WARMUP":"WARMUP_STOPPING";modepub_->publish(m);}

  std::string robot_ip_;
  double rtde_frequency_hz_{500},command_timeout_sec_{0.25},speedj_acceleration_{0.5};
  Joints maximum_joint_velocity_{};
  bool synchronize_with_filter_{true},require_fresh_command_before_enable_{true};
  double filter_arm_timeout_sec_{0.5};bool enable_singularity_protection_{false};
  double singularity_slow_threshold_{0.02},singularity_stop_threshold_{0.018};
  bool start_enabled_{false},move_to_initial_on_start_{false};
  Joints initial_joints_{};
  double initial_speed_{0.2},initial_acceleration_{0.3},initial_tolerance_{0.01},initial_timeout_{120};
  bool startup_pending_{false},initial_move_started_{false},initial_abort_{false},initial_stopping_aborted_{false};
  Clock::time_point initial_begin_{};
  bool warmup_allowed_{false};Joints warmup_initial_{},warmup_goal_{};
  double warmup_range_deg_{10},warmup_duration_sec_{20},warmup_speed_{0.1},
    warmup_acceleration_{0.2},warmup_tolerance_{0.01};int warmup_seed_{42};
  double warmup_initial_timeout_{120},warmup_leg_timeout_{30},warmup_return_timeout_{120},
    settle_sec_{0.5},stationary_threshold_{0.02};
  Mode mode_{Mode::Disabled};Phase phase_{Phase::ToInitial};
  bool enabled_{false},software_stop_{false},filter_armed_{false},have_command_{false};
  bool last_speed_active_{false},stop_velocity_requested_{false},stationary_{false};
  bool warmup_requested_{false},abort_requested_{false},warmup_move_started_{false};
  bool return_pending_{false},stop_warmup_aborted_{false};
  Joints command_{};double manip_{0};std::mt19937 warmup_rng_{};
  Clock::time_point command_time_{},filter_time_{},warmup_begin_{},warmup_leg_begin_{},settle_begin_{};
  std::unique_ptr<ur_rtde::RTDEControlInterface> control_;
  std::unique_ptr<ur_rtde::RTDEReceiveInterface> receive_;
  URCustom model_;
  std::array<ButterworthLowPass,6> filters_;
  Eigen::VectorXd previous_pose_;rclcpp::Time previous_time_{0,0,RCL_ROS_TIME};bool have_pose_{false};
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr qpub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr posepub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr twistpub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ftpub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr manipub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr enabledpub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr statuspub_,modepub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr qsub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enablesub_,filtersub_,stopsub_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr warmup_srv_,abort_srv_,reset_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};
} // namespace ur_pkg

int main(int argc,char** argv){
  rclcpp::init(argc,argv);int result=0;
  try{rclcpp::spin(std::make_shared<ur_pkg::URDriverNode>());}
  catch(const std::exception& e){RCLCPP_FATAL(rclcpp::get_logger("ur_driver_node"),"Fatal: %s",e.what());result=1;}
  if(rclcpp::ok())rclcpp::shutdown();return result;
}
