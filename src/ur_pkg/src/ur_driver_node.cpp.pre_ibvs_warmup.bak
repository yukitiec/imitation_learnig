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
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ur_pkg
{
namespace
{
constexpr std::size_t kDof = 6;
constexpr double kPi = 3.14159265358979323846;
using JointArray = std::array<double, kDof>;

JointArray toArray(const std::vector<double> & values, const std::string & name)
{
  if (values.size() != kDof) {
    throw std::invalid_argument(name + " must contain exactly six values.");
  }
  JointArray output{};
  std::copy(values.cbegin(), values.cend(), output.begin());
  return output;
}

bool allFinite(const JointArray & values)
{
  return std::all_of(values.cbegin(), values.cend(), [](const double value) {
    return std::isfinite(value);
  });
}

Eigen::VectorXd pose6ToPose7(const Eigen::VectorXd & pose6)
{
  if (pose6.size() != 6) {
    throw std::runtime_error("pose6ToPose7 requires six values.");
  }

  const Eigen::Vector3d position = pose6.head<3>();
  const Eigen::Vector3d rotation_vector = pose6.tail<3>();
  Eigen::Quaterniond quaternion = Eigen::Quaterniond::Identity();
  const double angle = rotation_vector.norm();
  if (angle > 1.0e-12) {
    quaternion = Eigen::Quaterniond(Eigen::AngleAxisd(angle, rotation_vector / angle));
    quaternion.normalize();
  }

  Eigen::VectorXd pose7(7);
  pose7 << position.x(), position.y(), position.z(),
    quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z();
  return pose7;
}

Eigen::VectorXd computeRobotPose(URCustom & robot, const Eigen::VectorXd & joints)
{
  robot.cal_poseAll(joints);
  if (robot.pose6.size() != 6) {
    throw std::runtime_error("URCustom::pose6 must contain six values.");
  }
  return pose6ToPose7(robot.pose6);
}
}  // namespace

class ButterworthLowPass
{
public:
  ButterworthLowPass(const double cutoff_hz, const double sample_rate_hz)
  {
    if (!std::isfinite(cutoff_hz) || !std::isfinite(sample_rate_hz) ||
      cutoff_hz <= 0.0 || sample_rate_hz <= 0.0 || cutoff_hz >= 0.5 * sample_rate_hz)
    {
      throw std::invalid_argument("Invalid Butterworth filter frequency.");
    }

    const double normalized = 2.0 * kPi * cutoff_hz / sample_rate_hz;
    const double warped = 2.0 * sample_rate_hz * std::tan(normalized / 2.0);
    constexpr std::array<double, 2> q_values{0.54119610, 1.30656296};

    for (std::size_t index = 0; index < sections_.size(); ++index) {
      const double k = warped / (2.0 * sample_rate_hz);
      const double k2 = k * k;
      const double kq = k / q_values[index];
      const double denominator = 1.0 + kq + k2;
      sections_[index].b0 = k2 / denominator;
      sections_[index].b1 = 2.0 * k2 / denominator;
      sections_[index].b2 = k2 / denominator;
      sections_[index].a1 = 2.0 * (k2 - 1.0) / denominator;
      sections_[index].a2 = (1.0 - kq + k2) / denominator;
    }
  }

  double process(double input)
  {
    for (auto & section : sections_) {
      const double output = section.b0 * input + section.z1;
      section.z1 = section.b1 * input - section.a1 * output + section.z2;
      section.z2 = section.b2 * input - section.a2 * output;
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
  std::array<Biquad, 2> sections_{};
};

class URDriverNode final : public rclcpp::Node
{
public:
  URDriverNode()
  : Node("ur_driver_node"),
    force_filters_{
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0),
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0),
      ButterworthLowPass(20.0, 500.0), ButterworthLowPass(20.0, 500.0)}
  {
    declareAndReadParameters();
    validateParameters();
    createRosInterfaces();
    connectRtde();

    enabled_.store(false);
    filter_armed_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);

    if (move_to_initial_on_start_) {
      moveToInitialConfiguration();
    }

    if (synchronize_with_filter_ && start_enabled_) {
      RCLCPP_WARN(
        get_logger(),
        "start_enabled=true ignored because synchronize_with_filter=true. "
        "A fresh filter heartbeat and command are required.");
    } else if (start_enabled_) {
      enabled_.store(true);
    }

    const auto period = std::chrono::duration<double>(1.0 / rtde_frequency_hz_);
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&URDriverNode::timerCallback, this));

    publishStatus(enabled_.load() ? "INITIALIZED_ENABLED" : "INITIALIZED_DISABLED");
    publishDriverState();
    RCLCPP_WARN(
      get_logger(),
      "UR driver connected to %s. Startup move=%s; velocity output=%s; "
      "filter synchronization=%s; singularity protection=%s.",
      robot_ip_.c_str(), move_to_initial_on_start_ ? "completed" : "skipped",
      enabled_.load() ? "enabled" : "disabled",
      synchronize_with_filter_ ? "enabled" : "disabled",
      enable_singularity_protection_ ? "enabled" : "disabled");
  }

  ~URDriverNode() override
  {
    enabled_.store(false);
    zeroStoredCommand();
    try {
      if (rtde_control_) {
        sendImmediateZero();
        rtde_control_->speedStop(speedj_acceleration_);
        rtde_control_->stopScript();
      }
    } catch (const std::exception & exception) {
      if (rclcpp::ok()) {
        RCLCPP_ERROR(get_logger(), "RTDE shutdown error: %s", exception.what());
      }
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
  void declareAndReadParameters()
  {
    robot_ip_ = declare_parameter<std::string>("robot_ip", "192.168.58.1");
    rtde_frequency_hz_ = declare_parameter<double>("rtde_frequency_hz", 500.0);
    command_timeout_sec_ = declare_parameter<double>("command_timeout_sec", 0.25);
    maximum_joint_velocity_ = toArray(
      declare_parameter<std::vector<double>>(
        "maximum_joint_velocity", {0.10, 0.10, 0.10, 0.15, 0.15, 0.15}),
      "maximum_joint_velocity");
    speedj_acceleration_ = declare_parameter<double>("speedj_acceleration", 0.50);

    synchronize_with_filter_ = declare_parameter<bool>("synchronize_with_filter", true);
    require_fresh_command_before_enable_ =
      declare_parameter<bool>("require_fresh_command_before_enable", true);
    filter_arm_timeout_sec_ = declare_parameter<double>("filter_arm_timeout_sec", 0.50);

    enable_singularity_protection_ =
      declare_parameter<bool>("enable_singularity_protection", false);
    singularity_slow_threshold_ =
      declare_parameter<double>("singularity_slow_threshold", 0.020);
    singularity_stop_threshold_ =
      declare_parameter<double>("singularity_stop_threshold", 0.018);

    start_enabled_ = declare_parameter<bool>("start_enabled", false);
    move_to_initial_on_start_ = declare_parameter<bool>("move_to_initial_on_start", false);
    initial_move_speed_ = declare_parameter<double>("initial_move_speed", 0.20);
    initial_move_acceleration_ =
      declare_parameter<double>("initial_move_acceleration", 0.30);
    initial_move_tolerance_ = declare_parameter<double>("initial_move_tolerance", 0.01);
    init_joints_ = toArray(
      declare_parameter<std::vector<double>>(
        "init_joints", {3.15, 0.0, 0.0, -1.571, -4.722, 1.573}),
      "init_joints");
  }

  void validateParameters() const
  {
    auto require_positive = [](const double value, const char * name) {
        if (!std::isfinite(value) || value <= 0.0) {
          throw std::invalid_argument(std::string(name) + " must be finite and positive.");
        }
      };
    require_positive(rtde_frequency_hz_, "rtde_frequency_hz");
    require_positive(command_timeout_sec_, "command_timeout_sec");
    require_positive(speedj_acceleration_, "speedj_acceleration");
    require_positive(filter_arm_timeout_sec_, "filter_arm_timeout_sec");
    require_positive(initial_move_speed_, "initial_move_speed");
    require_positive(initial_move_acceleration_, "initial_move_acceleration");
    require_positive(initial_move_tolerance_, "initial_move_tolerance");

    if (!allFinite(maximum_joint_velocity_) ||
      std::any_of(maximum_joint_velocity_.cbegin(), maximum_joint_velocity_.cend(),
      [](const double value) {return value <= 0.0;}))
    {
      throw std::invalid_argument("maximum_joint_velocity must contain positive finite values.");
    }
    if (!allFinite(init_joints_)) {
      throw std::invalid_argument("init_joints contains nonfinite values.");
    }
    if (enable_singularity_protection_ &&
      (!std::isfinite(singularity_stop_threshold_) ||
      !std::isfinite(singularity_slow_threshold_) ||
      singularity_stop_threshold_ < 0.0 ||
      singularity_slow_threshold_ <= singularity_stop_threshold_))
    {
      throw std::invalid_argument("Singularity thresholds are inconsistent.");
    }
  }

  void createRosInterfaces()
  {
    pub_joint_state_ = create_publisher<sensor_msgs::msg::JointState>(
      "/q_robot", rclcpp::SensorDataQoS());
    pub_ee_pose_ = create_publisher<geometry_msgs::msg::PoseStamped>("/robot_ee_pose", 10);
    pub_ee_twist_ = create_publisher<geometry_msgs::msg::TwistStamped>("/robot_ee_twist", 10);
    pub_ft_ = create_publisher<std_msgs::msg::Float64MultiArray>(
      "/ur_ft", rclcpp::SensorDataQoS());
    pub_manipulability_ = create_publisher<std_msgs::msg::Float64>(
      "/ur_manipulability", 10);
    pub_enabled_ = create_publisher<std_msgs::msg::Bool>("/ur_driver/enabled", 10);
    pub_status_ = create_publisher<std_msgs::msg::String>("/ur_driver/status", 10);

    sub_qdot_command_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "/robot_qdot_cmd", 10,
      std::bind(&URDriverNode::qdotCommandCallback, this, std::placeholders::_1));
    sub_enable_ = create_subscription<std_msgs::msg::Bool>(
      "/ur_driver/enable", 10,
      std::bind(&URDriverNode::enableCallback, this, std::placeholders::_1));
    sub_filter_armed_ = create_subscription<std_msgs::msg::Bool>(
      "/learning_controller/armed", rclcpp::QoS(10).reliable(),
      std::bind(&URDriverNode::filterArmedCallback, this, std::placeholders::_1));
    sub_software_stop_ = create_subscription<std_msgs::msg::Bool>(
      "/ur_driver/software_stop", 10,
      std::bind(&URDriverNode::softwareStopCallback, this, std::placeholders::_1));

    set_enabled_service_ = create_service<std_srvs::srv::SetBool>(
      "/ur_driver/set_enabled",
      std::bind(
        &URDriverNode::setEnabledService, this,
        std::placeholders::_1, std::placeholders::_2));
    reset_stop_service_ = create_service<std_srvs::srv::Trigger>(
      "/ur_driver/reset_software_stop",
      std::bind(
        &URDriverNode::resetSoftwareStop, this,
        std::placeholders::_1, std::placeholders::_2));
  }

  void connectRtde()
  {
    try {
      rtde_control_ = std::make_unique<ur_rtde::RTDEControlInterface>(
        robot_ip_, rtde_frequency_hz_);
      rtde_receive_ = std::make_unique<ur_rtde::RTDEReceiveInterface>(
        robot_ip_, rtde_frequency_hz_);
      if (!rtde_control_->isConnected() || !rtde_receive_->isConnected()) {
        throw std::runtime_error("One or more RTDE interfaces are not connected.");
      }
    } catch (const std::exception & exception) {
      throw std::runtime_error(std::string("RTDE connection failed: ") + exception.what());
    }
  }

  void moveToInitialConfiguration()
  {
    if (!rtde_control_ || !rtde_receive_) {
      throw std::runtime_error("Cannot perform startup move because RTDE is unavailable.");
    }

    enabled_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    const std::vector<double> target(init_joints_.cbegin(), init_joints_.cend());
    const std::vector<double> current = rtde_receive_->getActualQ();
    if (current.size() < kDof) {
      throw std::runtime_error("Could not read current joints before startup moveJ.");
    }

    double initial_error = 0.0;
    for (std::size_t index = 0; index < kDof; ++index) {
      initial_error = std::max(initial_error, std::abs(target[index] - current[index]));
    }
    RCLCPP_WARN(
      get_logger(),
      "STARTUP ROBOT MOTION: max error=%.6f rad, speed=%.3f rad/s, acceleration=%.3f rad/s^2.",
      initial_error, initial_move_speed_, initial_move_acceleration_);
    publishStatus("MOVING_TO_INITIAL_CONFIGURATION");

    if (initial_error > initial_move_tolerance_ &&
      !rtde_control_->moveJ(target, initial_move_speed_, initial_move_acceleration_, false))
    {
      software_stop_.store(true);
      publishStatus("INITIAL_MOVE_FAILED");
      throw std::runtime_error("RTDE moveJ returned false during startup initialization.");
    }

    const std::vector<double> reached = rtde_receive_->getActualQ();
    if (reached.size() < kDof) {
      throw std::runtime_error("Could not read joints after startup moveJ.");
    }
    double final_error = 0.0;
    for (std::size_t index = 0; index < kDof; ++index) {
      final_error = std::max(final_error, std::abs(target[index] - reached[index]));
    }
    if (final_error > initial_move_tolerance_) {
      software_stop_.store(true);
      publishStatus("INITIAL_MOVE_OUTSIDE_TOLERANCE");
      throw std::runtime_error("Startup moveJ final error exceeds tolerance.");
    }

    enabled_.store(false);
    software_stop_.store(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);
    previous_pose_.resize(0);
    have_previous_pose_ = false;
    publishStatus("INITIAL_CONFIGURATION_REACHED_DISABLED");
  }

  void qdotCommandCallback(const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != kDof) {
      latchDriverStop("Invalid /robot_qdot_cmd length");
      return;
    }

    JointArray command{};
    for (std::size_t index = 0; index < kDof; ++index) {
      const double value = message->data[index];
      if (!std::isfinite(value)) {
        latchDriverStop("Nonfinite /robot_qdot_cmd");
        return;
      }
      command[index] = std::clamp(
        value, -maximum_joint_velocity_[index], maximum_joint_velocity_[index]);
    }

    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      latest_command_ = command;
      last_command_time_ = now();
      have_command_ = true;
    }

    if (synchronize_with_filter_ && filter_armed_.load() &&
      !software_stop_.load() && !enabled_.load())
    {
      enableFromSynchronizedState("FRESH_COMMAND_RECEIVED_DRIVER_ENABLED");
    }
  }

  void filterArmedCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (!synchronize_with_filter_) {
      return;
    }

    last_filter_arm_time_ = now();
    if (!message->data) {
      filter_armed_.store(false);
      disableVelocityOutput("FILTER_DISARMED", true);
      return;
    }

    filter_armed_.store(true);
    if (software_stop_.load()) {
      publishStatus("FILTER_ARMED_ENABLE_REJECTED_SOFTWARE_STOP");
      return;
    }

    if (!require_fresh_command_before_enable_ || commandIsFresh()) {
      enableFromSynchronizedState("FILTER_ARMED_DRIVER_ENABLED");
    } else {
      enabled_.store(false);
      publishStatus("FILTER_ARMED_WAITING_FOR_FRESH_COMMAND");
    }
  }

  bool commandIsFresh() const
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    if (!have_command_) {
      return false;
    }
    const double age = (now() - last_command_time_).seconds();
    return std::isfinite(age) && age >= 0.0 && age <= command_timeout_sec_;
  }

  void enableFromSynchronizedState(const std::string & status)
  {
    if (software_stop_.load() ||
      (synchronize_with_filter_ && !filter_armed_.load()) ||
      (require_fresh_command_before_enable_ && !commandIsFresh()))
    {
      return;
    }
    const bool was_enabled = enabled_.exchange(true);
    if (!was_enabled) {
      publishStatus(status);
      publishDriverState();
      RCLCPP_WARN(get_logger(), "UR velocity output enabled by synchronized filter state.");
    }
  }

  void enableCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (!message->data) {
      disableVelocityOutput("MANUALLY_DISABLED", true);
      return;
    }
    std::string reason;
    if (!canEnable(reason)) {
      publishStatus("MANUAL_ENABLE_REJECTED: " + reason);
      RCLCPP_ERROR(get_logger(), "Manual enable rejected: %s", reason.c_str());
      return;
    }
    enabled_.store(true);
    publishStatus("MANUALLY_ENABLED");
    publishDriverState();
  }

  void setEnabledService(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response)
  {
    if (!request->data) {
      disableVelocityOutput("SERVICE_DISABLED", true);
      response->success = true;
      response->message = "UR driver disabled.";
      return;
    }

    std::string reason;
    if (!canEnable(reason)) {
      response->success = false;
      response->message = "Cannot enable: " + reason;
      publishStatus("SERVICE_ENABLE_REJECTED: " + reason);
      return;
    }
    enabled_.store(true);
    publishStatus("SERVICE_ENABLED");
    publishDriverState();
    response->success = true;
    response->message = "UR driver enabled.";
  }

  bool canEnable(std::string & reason) const
  {
    if (software_stop_.load()) {
      reason = "software stop is latched";
      return false;
    }
    if (!rtde_control_ || !rtde_receive_ ||
      !rtde_control_->isConnected() || !rtde_receive_->isConnected())
    {
      reason = "RTDE is not connected";
      return false;
    }
    if (synchronize_with_filter_ && !filter_armed_.load()) {
      reason = "ACT filter is disarmed";
      return false;
    }
    if (require_fresh_command_before_enable_ && !commandIsFresh()) {
      reason = "no fresh velocity command is available";
      return false;
    }
    return true;
  }

  void softwareStopCallback(const std_msgs::msg::Bool::SharedPtr message)
  {
    if (message->data) {
      latchDriverStop("External software-stop request");
    }
  }

  void resetSoftwareStop(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    software_stop_.store(false);
    filter_armed_.store(false);
    disableVelocityOutput("SOFTWARE_STOP_RESET_DISABLED", true);
    response->success = true;
    response->message = "UR driver software stop reset. Driver remains disabled.";
  }

  void timerCallback()
  {
    if (!rtde_control_ || !rtde_receive_) {
      latchDriverStop("RTDE interfaces are null");
      return;
    }

    const auto cycle_start = rtde_control_->initPeriod();
    try {
      if (!rtde_control_->isConnected() || !rtde_receive_->isConnected()) {
        throw std::runtime_error("RTDE disconnected");
      }

      const rclcpp::Time timestamp = now();
      const std::vector<double> q = rtde_receive_->getActualQ();
      const std::vector<double> qd = rtde_receive_->getActualQd();
      if (q.size() < kDof || qd.size() < kDof) {
        throw std::runtime_error("Invalid RTDE joint-state size");
      }

      Eigen::VectorXd q_eigen(kDof);
      Eigen::VectorXd qd_eigen(kDof);
      for (std::size_t index = 0; index < kDof; ++index) {
        q_eigen(index) = q[index];
        qd_eigen(index) = qd[index];
      }

      const Eigen::VectorXd ee_pose = computeRobotPose(robot_model_, q_eigen);
      const Eigen::VectorXd ee_twist = computeEeTwist(ee_pose, timestamp);
      robot_model_.cal_jacobian(q_eigen);
      const double manipulability = calculateManipulability(robot_model_.J);

      publishRobotState(timestamp, q_eigen, qd_eigen, ee_pose, ee_twist, manipulability);
      publishFilteredForce();
      sendSpeedJ(buildSafeCommand(manipulability));
      publishDriverState();
    } catch (const std::exception & exception) {
      latchDriverStop(std::string("RTDE cycle exception: ") + exception.what());
      try {
        sendImmediateZero();
      } catch (...) {
      }
    }

    try {
      rtde_control_->waitPeriod(cycle_start);
    } catch (const std::exception & exception) {
      latchDriverStop(std::string("waitPeriod exception: ") + exception.what());
    }
  }

  JointArray buildSafeCommand(const double manipulability)
  {
    JointArray command{};
    if (!enabled_.load() || software_stop_.load()) {
      return command;
    }

    if (synchronize_with_filter_) {
      if (!filter_armed_.load()) {
        disableVelocityOutput("FILTER_DISARMED", false);
        return {};
      }
      const double heartbeat_age = (now() - last_filter_arm_time_).seconds();
      if (!std::isfinite(heartbeat_age) || heartbeat_age < 0.0 ||
        heartbeat_age > filter_arm_timeout_sec_)
      {
        disableVelocityOutput("FILTER_ARM_HEARTBEAT_TIMEOUT", false);
        return {};
      }
    }

    rclcpp::Time command_time;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (!have_command_) {
        return {};
      }
      command = latest_command_;
      command_time = last_command_time_;
    }

    const double command_age = (now() - command_time).seconds();
    if (!std::isfinite(command_age) || command_age < 0.0 || command_age > command_timeout_sec_) {
      latchDriverStop("Velocity command watchdog timeout");
      return {};
    }

    double singularity_scale = 1.0;
    if (enable_singularity_protection_) {
      if (!std::isfinite(manipulability)) {
        latchDriverStop("Nonfinite manipulability");
        return {};
      }
      if (manipulability <= singularity_stop_threshold_) {
        latchDriverStop("Critical kinematic singularity proximity");
        return {};
      }
      if (manipulability < singularity_slow_threshold_) {
        singularity_scale = std::clamp(
          (manipulability - singularity_stop_threshold_) /
          (singularity_slow_threshold_ - singularity_stop_threshold_), 0.0, 1.0);
      }
    }

    for (std::size_t index = 0; index < kDof; ++index) {
      command[index] = std::clamp(
        command[index] * singularity_scale,
        -maximum_joint_velocity_[index], maximum_joint_velocity_[index]);
    }

    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Driver: enabled=%s filter=%s stop=%s age=%.4f manip=%.8f scale=%.3f "
      "qdot=[%.4f %.4f %.4f %.4f %.4f %.4f]",
      enabled_.load() ? "true" : "false", filter_armed_.load() ? "armed" : "disarmed",
      software_stop_.load() ? "true" : "false", command_age, manipulability,
      singularity_scale, command[0], command[1], command[2], command[3], command[4], command[5]);
    return command;
  }

  void disableVelocityOutput(const std::string & status, const bool send_stop)
  {
    const bool was_enabled = enabled_.exchange(false);
    zeroStoredCommand();
    last_applied_command_.fill(0.0);
    if (send_stop && was_enabled) {
      try {
        if (rtde_control_ && rtde_control_->isConnected()) {
          sendImmediateZero();
          rtde_control_->speedStop(speedj_acceleration_);
        }
      } catch (const std::exception & exception) {
        RCLCPP_ERROR(get_logger(), "Failed to stop velocity output: %s", exception.what());
      }
    }
    publishStatus(status);
    publishDriverState();
  }

  void sendSpeedJ(const JointArray & command)
  {
    const std::vector<double> command_vector(command.cbegin(), command.cend());
    if (!rtde_control_->speedJ(command_vector, speedj_acceleration_, 1.0 / rtde_frequency_hz_)) {
      throw std::runtime_error("RTDE speedJ returned false.");
    }
    last_applied_command_ = command;
  }

  void sendImmediateZero()
  {
    const std::vector<double> zero(kDof, 0.0);
    rtde_control_->speedJ(zero, speedj_acceleration_, 1.0 / rtde_frequency_hz_);
    last_applied_command_.fill(0.0);
  }

  void latchDriverStop(const std::string & reason)
  {
    const bool was_stopped = software_stop_.exchange(true);
    enabled_.store(false);
    zeroStoredCommand();
    if (!was_stopped) {
      RCLCPP_ERROR(get_logger(), "UR DRIVER SOFTWARE STOP LATCHED: %s", reason.c_str());
      publishStatus("SOFTWARE_STOP_LATCHED: " + reason);
      publishDriverState();
    }
  }

  void zeroStoredCommand()
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    latest_command_.fill(0.0);
    have_command_ = false;
  }

  double calculateManipulability(const Eigen::MatrixXd & jacobian) const
  {
    if (jacobian.rows() != 6 || jacobian.cols() != 6 || !jacobian.allFinite()) {
      return 0.0;
    }
    double determinant = (jacobian.transpose() * jacobian).determinant();
    if (determinant < 0.0 && determinant > -1.0e-12) {
      determinant = 0.0;
    }
    return determinant >= 0.0 && std::isfinite(determinant) ? std::sqrt(determinant) : 0.0;
  }

  Eigen::VectorXd computeEeTwist(const Eigen::VectorXd & pose, const rclcpp::Time & timestamp)
  {
    Eigen::VectorXd twist = Eigen::VectorXd::Zero(6);
    if (!have_previous_pose_) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      have_previous_pose_ = true;
      return twist;
    }

    const double dt = (timestamp - previous_pose_time_).seconds();
    if (!std::isfinite(dt) || dt <= 1.0e-5 || dt > 0.1) {
      previous_pose_ = pose;
      previous_pose_time_ = timestamp;
      return twist;
    }

    twist.head<3>() = (pose.head<3>() - previous_pose_.head<3>()) / dt;
    Eigen::Quaterniond previous(previous_pose_(3), previous_pose_(4), previous_pose_(5), previous_pose_(6));
    Eigen::Quaterniond current(pose(3), pose(4), pose(5), pose(6));
    previous.normalize();
    current.normalize();
    Eigen::Quaterniond delta = current * previous.conjugate();
    if (delta.w() < 0.0) {
      delta.coeffs() *= -1.0;
    }
    delta.normalize();
    const Eigen::AngleAxisd angle_axis(delta);
    if (std::abs(angle_axis.angle()) > 1.0e-10) {
      twist.tail<3>() = angle_axis.axis() * angle_axis.angle() / dt;
    }

    previous_pose_ = pose;
    previous_pose_time_ = timestamp;
    return twist;
  }

  void publishFilteredForce()
  {
    const std::vector<double> force = rtde_receive_->getActualTCPForce();
    if (force.size() < kDof) {
      return;
    }
    std_msgs::msg::Float64MultiArray message;
    message.data.resize(kDof);
    for (std::size_t index = 0; index < kDof; ++index) {
      message.data[index] = force_filters_[index].process(force[index]);
    }
    pub_ft_->publish(message);
  }

  void publishRobotState(
    const rclcpp::Time & timestamp, const Eigen::VectorXd & q, const Eigen::VectorXd & qd,
    const Eigen::VectorXd & ee_pose, const Eigen::VectorXd & ee_twist,
    const double manipulability)
  {
    sensor_msgs::msg::JointState joint_message;
    joint_message.header.stamp = timestamp;
    joint_message.header.frame_id = "base";
    joint_message.name = {
      "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};
    joint_message.position.resize(kDof);
    joint_message.velocity.resize(kDof);
    for (std::size_t index = 0; index < kDof; ++index) {
      joint_message.position[index] = q(index);
      joint_message.velocity[index] = qd(index);
    }
    pub_joint_state_->publish(joint_message);

    geometry_msgs::msg::PoseStamped pose_message;
    pose_message.header = joint_message.header;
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
    pub_manipulability_->publish(manipulability_message);
  }

  void publishDriverState()
  {
    std_msgs::msg::Bool message;
    message.data = enabled_.load() && !software_stop_.load();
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
  double command_timeout_sec_{0.25};
  double speedj_acceleration_{0.50};
  bool synchronize_with_filter_{true};
  bool require_fresh_command_before_enable_{true};
  double filter_arm_timeout_sec_{0.50};
  bool start_enabled_{false};
  bool enable_singularity_protection_{false};
  double singularity_slow_threshold_{0.020};
  double singularity_stop_threshold_{0.018};
  JointArray maximum_joint_velocity_{};

  bool move_to_initial_on_start_{false};
  double initial_move_speed_{0.20};
  double initial_move_acceleration_{0.30};
  double initial_move_tolerance_{0.01};
  JointArray init_joints_{3.15, 0.0, 0.0, -1.571, -4.722, 1.573};

  std::unique_ptr<ur_rtde::RTDEControlInterface> rtde_control_;
  std::unique_ptr<ur_rtde::RTDEReceiveInterface> rtde_receive_;
  URCustom robot_model_;
  std::array<ButterworthLowPass, kDof> force_filters_;

  mutable std::mutex command_mutex_;
  JointArray latest_command_{};
  JointArray last_applied_command_{};
  rclcpp::Time last_command_time_{0, 0, RCL_ROS_TIME};
  bool have_command_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> filter_armed_{false};
  std::atomic<bool> software_stop_{false};
  rclcpp::Time last_filter_arm_time_{0, 0, RCL_ROS_TIME};

  Eigen::VectorXd previous_pose_;
  rclcpp::Time previous_pose_time_{0, 0, RCL_ROS_TIME};
  bool have_previous_pose_{false};

  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_qdot_command_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_enable_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_filter_armed_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_software_stop_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_joint_state_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_ee_pose_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr pub_ee_twist_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pub_ft_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr pub_manipulability_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_enabled_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_status_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr set_enabled_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_stop_service_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace ur_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int result = 0;
  try {
    rclcpp::spin(std::make_shared<ur_pkg::URDriverNode>());
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(rclcpp::get_logger("ur_driver_node"), "Fatal error: %s", exception.what());
    result = 1;
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return result;
}
