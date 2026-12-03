#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <ur_rtde/rtde_control_interface.h>
#include <ur_rtde/rtde_receive_interface.h>

#include "ur_pkg/robot/ur_custom.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ur_pkg
{

namespace
{

constexpr std::size_t DOF = 6;

Eigen::VectorXd pose6ToPose7(const Eigen::VectorXd & pose6)
{
  if (pose6.size() != 6) {
    throw std::runtime_error("pose6ToPose7 requires six values.");
  }

  Eigen::Vector3d position = pose6.head<3>();
  Eigen::Vector3d rotation_vector = pose6.tail<3>();

  Eigen::Quaterniond quaternion = Eigen::Quaterniond::Identity();

  const double angle = rotation_vector.norm();

  if (angle > 1.0e-12) {
    quaternion = Eigen::Quaterniond(
      Eigen::AngleAxisd(angle, rotation_vector / angle));
    quaternion.normalize();
  }

  Eigen::VectorXd pose7(7);
  pose7 <<
    position.x(),
    position.y(),
    position.z(),
    quaternion.w(),
    quaternion.x(),
    quaternion.y(),
    quaternion.z();

  return pose7;
}

Eigen::VectorXd computeRobotPose(
  URCustom & robot,
  const Eigen::VectorXd & q)
{
  robot.cal_poseAll(q);

  if (robot.pose6.size() != 6) {
    throw std::runtime_error(
            "URCustom::pose6 must contain six values.");
  }

  return pose6ToPose7(robot.pose6);
}

std::array<double, DOF> toArray(
  const std::vector<double> & values,
  const std::string & name)
{
  if (values.size() != DOF) {
    throw std::invalid_argument(
            name + " must contain exactly six values.");
  }

  std::array<double, DOF> output{};

  std::copy(values.begin(), values.end(), output.begin());

  return output;
}

bool allFinite(const std::array<double, DOF> & values)
{
    return std::all_of(
        values.begin(),
        values.end(),
        [](double value) { return std::isfinite(value); });
}

}  // namespace

class ButterworthLPF
{
public:
  ButterworthLPF(double cutoff_hz, double sample_rate_hz)
  {
    const double wc =
      2.0 * M_PI * cutoff_hz / sample_rate_hz;

    const double wa =
      2.0 * sample_rate_hz * std::tan(wc / 2.0);

    const double q_values[2] = {
      0.54119610,
      1.30656296
    };

    for (std::size_t index = 0; index < 2; ++index) {
      const double q = q_values[index];
      const double k = wa / (2.0 * sample_rate_hz);
      const double k2 = k * k;
      const double kq = k / q;
      const double denominator = 1.0 + kq + k2;

      sections_[index].b0 = k2 / denominator;
      sections_[index].b1 = 2.0 * k2 / denominator;
      sections_[index].b2 = k2 / denominator;
      sections_[index].a1 =
        2.0 * (k2 - 1.0) / denominator;
      sections_[index].a2 =
        (1.0 - kq + k2) / denominator;
    }
  }

  double process(double input)
  {
    for (auto & section : sections_) {
      const double output =
        section.b0 * input + section.z1;

      section.z1 =
        section.b1 * input -
        section.a1 * output +
        section.z2;

      section.z2 =
        section.b2 * input -
        section.a2 * output;

      input = output;
    }

    return input;
  }

private:
  struct Biquad
  {
    double b0{0.0};
    double b1{0.0};
    double b2{0.0};
    double a1{0.0};
    double a2{0.0};
    double z1{0.0};
    double z2{0.0};
  };

  std::array<Biquad, 2> sections_;
};

class URDriverNode : public rclcpp::Node
{
public:
  URDriverNode()
  : Node("ur_driver_node"),
    lpf_fx_(20.0, 500.0),
    lpf_fy_(20.0, 500.0),
    lpf_fz_(20.0, 500.0),
    lpf_tx_(20.0, 500.0),
    lpf_ty_(20.0, 500.0),
    lpf_tz_(20.0, 500.0)
  {
    robot_ip_ =
      declare_parameter<std::string>(
        "robot_ip",
        "192.168.58.1");

    rtde_frequency_hz_ =
      declare_parameter<double>(
        "rtde_frequency_hz",
        500.0);

    command_timeout_sec_ =
      declare_parameter<double>(
        "command_timeout_sec",
        0.10);

    maximum_joint_velocity_ =
      toArray(
        declare_parameter<std::vector<double>>(
          "maximum_joint_velocity",
          {0.10, 0.10, 0.10, 0.15, 0.15, 0.15}),
        "maximum_joint_velocity");

    speedj_acceleration_ =
      declare_parameter<double>(
        "speedj_acceleration",
        0.50);

    singularity_slow_threshold_ =
      declare_parameter<double>(
        "singularity_slow_threshold",
        0.020);

    singularity_stop_threshold_ =
      declare_parameter<double>(
        "singularity_stop_threshold",
        0.018);

    start_enabled_ =
      declare_parameter<bool>(
        "start_enabled",
        false);

    validateParameters();

    enabled_.store(start_enabled_);
    software_stop_.store(false);

    latest_command_.fill(0.0);
    last_applied_command_.fill(0.0);

    pub_joint_state_ =
      create_publisher<sensor_msgs::msg::JointState>(
        "/q_robot",
        rclcpp::SensorDataQoS());

    pub_ee_pose_ =
      create_publisher<geometry_msgs::msg::PoseStamped>(
        "/robot_ee_pose",
        10);

    pub_ee_twist_ =
      create_publisher<geometry_msgs::msg::TwistStamped>(
        "/robot_ee_twist",
        10);

    pub_ft_ =
      create_publisher<std_msgs::msg::Float64MultiArray>(
        "/ur_ft",
        rclcpp::SensorDataQoS());

    pub_manipulability_ =
      create_publisher<std_msgs::msg::Float64>(
        "/ur_manipulability",
        10);

    pub_enabled_ =
      create_publisher<std_msgs::msg::Bool>(
        "/ur_driver/enabled",
        10);

    pub_status_ =
      create_publisher<std_msgs::msg::String>(
        "/ur_driver/status",
        10);

    sub_qdot_command_ =
      create_subscription<std_msgs::msg::Float64MultiArray>(
        "/robot_qdot_cmd",
        10,
        std::bind(
          &URDriverNode::qdotCommandCallback,
          this,
          std::placeholders::_1));

    sub_enable_ =
      create_subscription<std_msgs::msg::Bool>(
        "/ur_driver/enable",
        10,
        std::bind(
          &URDriverNode::enableCallback,
          this,
          std::placeholders::_1));

    sub_software_stop_ =
      create_subscription<std_msgs::msg::Bool>(
        "/ur_driver/software_stop",
        10,
        std::bind(
          &URDriverNode::softwareStopCallback,
          this,
          std::placeholders::_1));

    reset_stop_service_ =
      create_service<std_srvs::srv::Trigger>(
        "/ur_driver/reset_software_stop",
        std::bind(
          &URDriverNode::resetSoftwareStop,
          this,
          std::placeholders::_1,
          std::placeholders::_2));

    connectRtde();

    const auto period =
      std::chrono::duration<double>(
      1.0 / rtde_frequency_hz_);

    timer_ =
      create_wall_timer(
        std::chrono::duration_cast<
          std::chrono::nanoseconds>(period),
        std::bind(
          &URDriverNode::timerCallback,
          this));

    publishStatus(
      start_enabled_ ?
      "CONNECTED_DISABLED_CHECK_REQUIRED" :
      "CONNECTED_DISABLED");

    RCLCPP_WARN(
      get_logger(),
      "UR driver connected to %s. Motion output is %s.",
      robot_ip_.c_str(),
      start_enabled_ ? "ENABLED" : "DISABLED");
  }

  ~URDriverNode() override
  {
    requestSafeStop("Node shutdown");

    try {
      if (rtde_control_) {
        rtde_control_->speedStop(speedj_acceleration_);
        rtde_control_->stopScript();
      }
    } catch (const std::exception & exception) {
      RCLCPP_ERROR(
        get_logger(),
        "RTDE shutdown error: %s",
        exception.what());
    }

    try {
      if (rtde_control_) {
        rtde_control_->disconnect();
      }

      if (rtde_receive_) {
        rtde_receive_->disconnect();
      }
    } catch (...) {
    }
  }

private:
  void validateParameters()
  {
    if (rtde_frequency_hz_ <= 0.0) {
      throw std::invalid_argument(
              "rtde_frequency_hz must be positive.");
    }

    if (command_timeout_sec_ <= 0.0) {
      throw std::invalid_argument(
              "command_timeout_sec must be positive.");
    }

    if (speedj_acceleration_ <= 0.0) {
      throw std::invalid_argument(
              "speedj_acceleration must be positive.");
    }

    if (!allFinite(maximum_joint_velocity_)) {
      throw std::invalid_argument(
              "maximum_joint_velocity contains nonfinite values.");
    }

    for (const double limit : maximum_joint_velocity_) {
      if (limit <= 0.0) {
        throw std::invalid_argument(
                "Every velocity limit must be positive.");
      }
    }

    if (
      singularity_stop_threshold_ < 0.0 ||
      singularity_slow_threshold_ <=
      singularity_stop_threshold_)
    {
      throw std::invalid_argument(
              "Singularity thresholds are inconsistent.");
    }
  }

  void connectRtde()
  {
    try {
      /*
       * No RTDE objects are constructed at file scope. Construction can throw,
       * so connection is deliberately performed after ROS initialization.
       */
      rtde_control_ =
        std::make_unique<
        ur_rtde::RTDEControlInterface>(
        robot_ip_,
        rtde_frequency_hz_);

      rtde_receive_ =
        std::make_unique<
        ur_rtde::RTDEReceiveInterface>(
        robot_ip_,
        rtde_frequency_hz_);

      if (
        !rtde_control_->isConnected() ||
        !rtde_receive_->isConnected())
      {
        throw std::runtime_error(
                "One or more RTDE interfaces are not connected.");
      }
    } catch (const std::exception & exception) {
      throw std::runtime_error(
              std::string("RTDE connection failed: ") +
              exception.what());
    }
  }

  void qdotCommandCallback(
    const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != DOF) {
      requestSafeStop(
        "Invalid /robot_qdot_cmd length");
      return;
    }

    std::array<double, DOF> command{};

    for (std::size_t index = 0; index < DOF; ++index) {
      const double value = message->data[index];

      if (!std::isfinite(value)) {
        requestSafeStop(
          "Nonfinite /robot_qdot_cmd");
        return;
      }

      command[index] = std::clamp(
        value,
        -maximum_joint_velocity_[index],
        maximum_joint_velocity_[index]);
    }

    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      latest_command_ = command;
      last_command_time_ = now();
      have_command_ = true;
    }
  }

  void enableCallback(
    const std_msgs::msg::Bool::SharedPtr message)
  {
    if (message->data && software_stop_.load()) {
      RCLCPP_ERROR(
        get_logger(),
        "Cannot enable while the software stop is latched.");
      return;
    }

    enabled_.store(message->data);

    if (!message->data) {
      zeroStoredCommand();
    }

    publishStatus(
      message->data ? "ENABLED" : "DISABLED");
  }

  void softwareStopCallback(
    const std_msgs::msg::Bool::SharedPtr message)
  {
    if (message->data) {
      software_stop_.store(true);
      enabled_.store(false);
      zeroStoredCommand();
      publishStatus("SOFTWARE_STOP_LATCHED");
    }
  }

  void resetSoftwareStop(
    const std::shared_ptr<
      std_srvs::srv::Trigger::Request>,
    std::shared_ptr<
      std_srvs::srv::Trigger::Response> response)
  {
    zeroStoredCommand();
    enabled_.store(false);
    software_stop_.store(false);

    response->success = true;
    response->message =
      "Software stop reset. Driver remains disabled.";

    publishStatus("SOFTWARE_STOP_RESET_DISABLED");
  }

  void timerCallback()
  {
    const auto cycle_start =
      rtde_control_->initPeriod();

    try {
      if (
        !rtde_control_->isConnected() ||
        !rtde_receive_->isConnected())
      {
        requestSafeStop("RTDE disconnected");
        return;
      }

      const rclcpp::Time timestamp = now();

      const std::vector<double> q =
        rtde_receive_->getActualQ();

      const std::vector<double> qd =
        rtde_receive_->getActualQd();

      if (q.size() < DOF || qd.size() < DOF) {
        requestSafeStop(
          "Invalid RTDE joint-state size");
        return;
      }

      Eigen::VectorXd q_eigen(DOF);
      Eigen::VectorXd qd_eigen(DOF);

      for (std::size_t index = 0; index < DOF; ++index) {
        q_eigen(index) = q[index];
        qd_eigen(index) = qd[index];
      }

      const Eigen::VectorXd ee_pose =
        computeRobotPose(robot_model_, q_eigen);

      const Eigen::VectorXd ee_twist =
        computeEeTwist(ee_pose, timestamp);

      robot_model_.cal_jacobian(q_eigen);
      const double manipulability =
        calculateManipulability(robot_model_.J);

      publishRobotState(
        timestamp,
        q_eigen,
        qd_eigen,
        ee_pose,
        ee_twist,
        manipulability);

      publishFilteredForce();

      const std::array<double, DOF> command =
        buildSafeCommand(manipulability);

      sendSpeedJ(command);
      publishDriverState();

    } catch (const std::exception & exception) {
      requestSafeStop(
        std::string("RTDE cycle exception: ") +
        exception.what());

      try {
        sendSpeedJ({});
      } catch (...) {
      }
    }

    rtde_control_->waitPeriod(cycle_start);
  }

  std::array<double, DOF> buildSafeCommand(
    double manipulability)
  {
    std::array<double, DOF> command{};

    if (
      !enabled_.load() ||
      software_stop_.load())
    {
      return command;
    }

    rclcpp::Time command_time;
    bool have_command = false;

    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      command = latest_command_;
      command_time = last_command_time_;
      have_command = have_command_;
    }

    if (!have_command) {
      return {};
    }

    const double command_age =
      (now() - command_time).seconds();

    if (
      command_age < 0.0 ||
      command_age > command_timeout_sec_)
    {
      requestSafeStop("Velocity command watchdog timeout");
      return {};
    }

    /*
     * Joint-to-joint GELLO control does not require J^-1.
     * Manipulability is used as a speed governor only.
     */
    if (manipulability <= singularity_stop_threshold_) {
      requestSafeStop(
        "Critical kinematic singularity proximity");
      return {};
    }

    double singularity_scale = 1.0;

    if (manipulability < singularity_slow_threshold_) {
      singularity_scale =
        (manipulability - singularity_stop_threshold_) /
        (singularity_slow_threshold_ -
        singularity_stop_threshold_);

      singularity_scale =
        std::clamp(singularity_scale, 0.0, 1.0);
    }

    for (std::size_t index = 0; index < DOF; ++index) {
      command[index] *= singularity_scale;

      command[index] = std::clamp(
        command[index],
        -maximum_joint_velocity_[index],
        maximum_joint_velocity_[index]);
    }

    return command;
  }

  void sendSpeedJ(
    const std::array<double, DOF> & command)
  {
    std::vector<double> command_vector(
      command.begin(),
      command.end());

    const bool success =
      rtde_control_->speedJ(
      command_vector,
      speedj_acceleration_,
      1.0 / rtde_frequency_hz_);

    if (!success) {
      throw std::runtime_error(
              "RTDE speedJ returned false.");
    }

    last_applied_command_ = command;
  }

  void requestSafeStop(const std::string & reason)
  {
    enabled_.store(false);
    zeroStoredCommand();

    RCLCPP_ERROR_THROTTLE(
      get_logger(),
      *get_clock(),
      1000,
      "Safe stop: %s",
      reason.c_str());

    publishStatus("SAFE_STOP: " + reason);
  }

  void zeroStoredCommand()
  {
    std::lock_guard<std::mutex> lock(command_mutex_);

    latest_command_.fill(0.0);
    have_command_ = false;
  }

  double calculateManipulability(
    const Eigen::MatrixXd & jacobian) const
  {
    if (
      jacobian.rows() != 6 ||
      jacobian.cols() != 6)
    {
      return 0.0;
    }

    const Eigen::MatrixXd jtj =
      jacobian.transpose() * jacobian;

    double determinant = jtj.determinant();

    /*
     * Small negative values can result from floating-point roundoff.
     */
    if (determinant < 0.0 && determinant > -1.0e-12) {
      determinant = 0.0;
    }

    if (
      determinant < 0.0 ||
      !std::isfinite(determinant))
    {
      return 0.0;
    }

    return std::sqrt(determinant);
  }

  Eigen::VectorXd computeEeTwist(
    const Eigen::VectorXd & pose,
    const rclcpp::Time & timestamp)
  {
    Eigen::VectorXd twist =
      Eigen::VectorXd::Zero(6);

    if (!have_previous_pose_) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      have_previous_pose_ = true;
      return twist;
    }

    const double dt =
      (timestamp - previous_pose_time_).seconds();

    if (dt <= 1.0e-5 || dt > 0.1) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      return twist;
    }

    twist.head<3>() =
      (pose.head<3>() -
      previous_pose_.head<3>()) / dt;

    Eigen::Quaterniond previous_quaternion(
      previous_pose_(3),
      previous_pose_(4),
      previous_pose_(5),
      previous_pose_(6));

    Eigen::Quaterniond current_quaternion(
      pose(3),
      pose(4),
      pose(5),
      pose(6));

    previous_quaternion.normalize();
    current_quaternion.normalize();

    Eigen::Quaterniond delta =
      current_quaternion *
      previous_quaternion.conjugate();

    if (delta.w() < 0.0) {
      delta.coeffs() *= -1.0;
    }

    delta.normalize();

    Eigen::AngleAxisd angle_axis(delta);

    if (std::abs(angle_axis.angle()) > 1.0e-10) {
      twist.tail<3>() =
        angle_axis.axis() *
        angle_axis.angle() / dt;
    }

    previous_pose_ = pose;
    previous_pose_time_ = timestamp;

    return twist;
  }

  void publishFilteredForce()
  {
    const std::vector<double> force =
      rtde_receive_->getActualTCPForce();

    if (force.size() < 6) {
      return;
    }

    std_msgs::msg::Float64MultiArray message;

    message.data = {
      lpf_fx_.process(force[0]),
      lpf_fy_.process(force[1]),
      lpf_fz_.process(force[2]),
      lpf_tx_.process(force[3]),
      lpf_ty_.process(force[4]),
      lpf_tz_.process(force[5])
    };

    pub_ft_->publish(message);
  }

  void publishRobotState(
    const rclcpp::Time & timestamp,
    const Eigen::VectorXd & q,
    const Eigen::VectorXd & qd,
    const Eigen::VectorXd & ee_pose,
    const Eigen::VectorXd & ee_twist,
    double manipulability)
  {
    sensor_msgs::msg::JointState joint_message;

    joint_message.header.stamp = timestamp;
    joint_message.header.frame_id = "base";

    joint_message.name = {
      "shoulder_pan_joint",
      "shoulder_lift_joint",
      "elbow_joint",
      "wrist_1_joint",
      "wrist_2_joint",
      "wrist_3_joint"
    };

    joint_message.position.resize(DOF);
    joint_message.velocity.resize(DOF);

    for (std::size_t index = 0; index < DOF; ++index) {
      joint_message.position[index] = q(index);
      joint_message.velocity[index] = qd(index);
    }

    pub_joint_state_->publish(joint_message);

    geometry_msgs::msg::PoseStamped pose_message;
    pose_message.header.stamp = timestamp;
    pose_message.header.frame_id = "base";

    pose_message.pose.position.x = ee_pose(0);
    pose_message.pose.position.y = ee_pose(1);
    pose_message.pose.position.z = ee_pose(2);

    pose_message.pose.orientation.w = ee_pose(3);
    pose_message.pose.orientation.x = ee_pose(4);
    pose_message.pose.orientation.y = ee_pose(5);
    pose_message.pose.orientation.z = ee_pose(6);

    pub_ee_pose_->publish(pose_message);

    geometry_msgs::msg::TwistStamped twist_message;
    twist_message.header = pose_message.header;

    twist_message.twist.linear.x = ee_twist(0);
    twist_message.twist.linear.y = ee_twist(1);
    twist_message.twist.linear.z = ee_twist(2);

    twist_message.twist.angular.x = ee_twist(3);
    twist_message.twist.angular.y = ee_twist(4);
    twist_message.twist.angular.z = ee_twist(5);

    pub_ee_twist_->publish(twist_message);

    std_msgs::msg::Float64 manipulability_message;
    manipulability_message.data = manipulability;

    pub_manipulability_->publish(
      manipulability_message);
  }

  void publishDriverState()
  {
    std_msgs::msg::Bool message;

    message.data =
      enabled_.load() &&
      !software_stop_.load();

    pub_enabled_->publish(message);
  }

  void publishStatus(const std::string & status)
  {
    std_msgs::msg::String message;
    message.data = status;

    pub_status_->publish(message);
  }

  std::string robot_ip_;

  double rtde_frequency_hz_{500.0};
  double command_timeout_sec_{0.10};
  double speedj_acceleration_{0.50};
  double singularity_slow_threshold_{0.020};
  double singularity_stop_threshold_{0.018};
  bool start_enabled_{false};

  std::array<double, DOF> maximum_joint_velocity_{};

  std::unique_ptr<
    ur_rtde::RTDEControlInterface> rtde_control_;

  std::unique_ptr<
    ur_rtde::RTDEReceiveInterface> rtde_receive_;

  URCustom robot_model_;

  ButterworthLPF lpf_fx_;
  ButterworthLPF lpf_fy_;
  ButterworthLPF lpf_fz_;
  ButterworthLPF lpf_tx_;
  ButterworthLPF lpf_ty_;
  ButterworthLPF lpf_tz_;

  std::mutex command_mutex_;

  std::array<double, DOF> latest_command_{};
  std::array<double, DOF> last_applied_command_{};

  rclcpp::Time last_command_time_{0, 0, RCL_ROS_TIME};
  bool have_command_{false};

  std::atomic<bool> enabled_{false};
  std::atomic<bool> software_stop_{false};

  Eigen::VectorXd previous_pose_;
  rclcpp::Time previous_pose_time_{0, 0, RCL_ROS_TIME};
  bool have_previous_pose_{false};

  rclcpp::Subscription<
    std_msgs::msg::Float64MultiArray>::SharedPtr
  sub_qdot_command_;

  rclcpp::Subscription<
    std_msgs::msg::Bool>::SharedPtr sub_enable_;

  rclcpp::Subscription<
    std_msgs::msg::Bool>::SharedPtr sub_software_stop_;

  rclcpp::Publisher<
    sensor_msgs::msg::JointState>::SharedPtr
  pub_joint_state_;

  rclcpp::Publisher<
    geometry_msgs::msg::PoseStamped>::SharedPtr
  pub_ee_pose_;

  rclcpp::Publisher<
    geometry_msgs::msg::TwistStamped>::SharedPtr
  pub_ee_twist_;

  rclcpp::Publisher<
    std_msgs::msg::Float64MultiArray>::SharedPtr
  pub_ft_;

  rclcpp::Publisher<
    std_msgs::msg::Float64>::SharedPtr
  pub_manipulability_;

  rclcpp::Publisher<
    std_msgs::msg::Bool>::SharedPtr
  pub_enabled_;

  rclcpp::Publisher<
    std_msgs::msg::String>::SharedPtr
  pub_status_;

  rclcpp::Service<
    std_srvs::srv::Trigger>::SharedPtr
  reset_stop_service_;

  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace ur_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node =
      std::make_shared<
      ur_pkg::URDriverNode>();

    rclcpp::spin(node);
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(
      rclcpp::get_logger("ur_driver_node"),
      "Fatal error: %s",
      exception.what());
  }

  rclcpp::shutdown();
  return 0;
}