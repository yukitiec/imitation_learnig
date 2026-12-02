#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace ur_pkg
{

namespace
{

constexpr std::size_t DOF = 6;//Degree of Freedom.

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

double maximumAbsolute(
  const std::array<double, DOF> & values)
{
  double result = 0.0;

  for (const double value : values) {
    result = std::max(result, std::abs(value));
  }

  return result;
}

}  // namespace

class GelloUrSafetyController : public rclcpp::Node
{
public:
  GelloUrSafetyController()
  : Node("gello_ur_safety_controller")
  {
    control_rate_hz_ =
      declare_parameter<double>(
        "control_rate_hz",
        100.0);

    position_gain_ =
      declare_parameter<double>(
        "position_gain",
        1.5);

    maximum_tracking_error_ =
      declare_parameter<double>(
        "maximum_tracking_error",
        0.30);

    alignment_tolerance_ =
      declare_parameter<double>(
        "alignment_tolerance",
        0.05);

    maximum_gello_step_ =
      declare_parameter<double>(
        "maximum_gello_step",
        0.25);

    maximum_gello_velocity_ =
      declare_parameter<double>(
        "maximum_gello_velocity",
        2.0);

    maximum_gello_acceleration_ =
      declare_parameter<double>(
        "maximum_gello_acceleration",
        20.0);

    gello_timeout_sec_ =
      declare_parameter<double>(
        "gello_timeout_sec",
        0.10);

    robot_timeout_sec_ =
      declare_parameter<double>(
        "robot_timeout_sec",
        0.05);

    singularity_slow_threshold_ =
      declare_parameter<double>(
        "singularity_slow_threshold",
        0.020);

    singularity_stop_threshold_ =
      declare_parameter<double>(
        "singularity_stop_threshold",
        0.018);

    joint_limit_margin_ =
      declare_parameter<double>(
        "joint_limit_margin",
        0.10);

    maximum_velocity_ =
      toArray(
        declare_parameter<std::vector<double>>(
          "maximum_velocity",
          {0.10, 0.10, 0.10, 0.15, 0.15, 0.15}),
        "maximum_velocity");

    maximum_acceleration_ =
      toArray(
        declare_parameter<std::vector<double>>(
          "maximum_acceleration",
          {0.50, 0.50, 0.50, 0.75, 0.75, 0.75}),
        "maximum_acceleration");

    /*
     * These must be replaced with limits approved for your workcell,
     * not merely the robot's broad mechanical range.
     */
    joint_lower_limits_ =
      toArray(
        declare_parameter<std::vector<double>>(
          "joint_lower_limits",
          {
            -6.28318530718,
            -6.28318530718,
            -6.28318530718,
            -6.28318530718,
            -6.28318530718,
            -6.28318530718
          }),
        "joint_lower_limits");

    joint_upper_limits_ =
      toArray(
        declare_parameter<std::vector<double>>(
          "joint_upper_limits",
          {
            6.28318530718,
            6.28318530718,
            6.28318530718,
            6.28318530718,
            6.28318530718,
            6.28318530718
          }),
        "joint_upper_limits");

    validateParameters();

    sub_gello_ =
      create_subscription<std_msgs::msg::Float64MultiArray>(
        "/q_gello",
        rclcpp::SensorDataQoS(),
        std::bind(
          &GelloUrSafetyController::gelloCallback,
          this,
          std::placeholders::_1));

    sub_robot_ =
      create_subscription<sensor_msgs::msg::JointState>(
        "/q_robot",
        rclcpp::SensorDataQoS(),
        std::bind(
          &GelloUrSafetyController::robotCallback,
          this,
          std::placeholders::_1));

    sub_manipulability_ =
      create_subscription<std_msgs::msg::Float64>(
        "/ur_manipulability",
        10,
        std::bind(
          &GelloUrSafetyController::manipulabilityCallback,
          this,
          std::placeholders::_1));

    pub_qdot_ =
      create_publisher<std_msgs::msg::Float64MultiArray>(
        "/robot_qdot_cmd",
        10);

    pub_driver_enable_ =
      create_publisher<std_msgs::msg::Bool>(
        "/ur_driver/enable",
        10);

    pub_driver_stop_ =
      create_publisher<std_msgs::msg::Bool>(
        "/ur_driver/software_stop",
        10);

    pub_armed_ =
      create_publisher<std_msgs::msg::Bool>(
        "/gello/control_armed",
        10);

    pub_status_ =
      create_publisher<std_msgs::msg::String>(
        "/gello/control_status",
        10);

    arm_service_ =
      create_service<std_srvs::srv::SetBool>(
        "/gello/arm",
        std::bind(
          &GelloUrSafetyController::armService,
          this,
          std::placeholders::_1,
          std::placeholders::_2));

    reset_service_ =
      create_service<std_srvs::srv::Trigger>(
        "/gello/reset_stop",
        std::bind(
          &GelloUrSafetyController::resetStopService,
          this,
          std::placeholders::_1,
          std::placeholders::_2));

    const auto period =
      std::chrono::duration<double>(
      1.0 / control_rate_hz_);

    timer_ =
      create_wall_timer(
        std::chrono::duration_cast<
          std::chrono::nanoseconds>(period),
        std::bind(
          &GelloUrSafetyController::controlCallback,
          this));

    publishZero();
    setDriverEnabled(false);
    publishStatus("DISARMED");

    RCLCPP_WARN(
      get_logger(),
      "GELLO safety controller started DISARMED.");
  }

  ~GelloUrSafetyController() override
  {
    publishZero();
    setDriverEnabled(false);
  }

private:
  void validateParameters()
  {
    if (
      control_rate_hz_ <= 0.0 ||
      position_gain_ <= 0.0 ||
      maximum_tracking_error_ <= 0.0 ||
      alignment_tolerance_ <= 0.0 ||
      maximum_gello_step_ <= 0.0 ||
      maximum_gello_velocity_ <= 0.0 ||
      maximum_gello_acceleration_ <= 0.0)
    {
      throw std::invalid_argument(
              "Controller parameters must be positive.");
    }

    if (
      alignment_tolerance_ >=
      maximum_tracking_error_)
    {
      throw std::invalid_argument(
              "alignment_tolerance must be less than "
              "maximum_tracking_error.");
    }

    for (std::size_t index = 0; index < DOF; ++index) {
      if (
        maximum_velocity_[index] <= 0.0 ||
        maximum_acceleration_[index] <= 0.0 ||
        joint_lower_limits_[index] >=
        joint_upper_limits_[index])
      {
        throw std::invalid_argument(
                "Invalid joint safety parameter at index " +
                std::to_string(index));
      }
    }
  }

  void gelloCallback(
    const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != DOF) {
      latchStop("Invalid /q_gello length");
      return;
    }

    const rclcpp::Time timestamp = now();
    std::array<double, DOF> current{};

    for (std::size_t index = 0; index < DOF; ++index) {
      current[index] = message->data[index];

      if (!std::isfinite(current[index])) {
        latchStop("Nonfinite GELLO position");
        return;
      }
    }

    if (have_gello_) {
      const double dt =
        (timestamp - last_gello_time_).seconds();

      if (dt > 1.0e-4 && dt < 0.5) {
        std::array<double, DOF> velocity{};

        for (std::size_t index = 0; index < DOF; ++index) {
          const double step =
            current[index] -
            q_gello_[index];

          if (std::abs(step) > maximum_gello_step_) {
            latchStop(
              "GELLO discontinuity/drop detected");
            return;
          }

          velocity[index] = step / dt;

          if (
            std::abs(velocity[index]) >
            maximum_gello_velocity_)
          {
            latchStop(
              "Excessive GELLO velocity/drop detected");
            return;
          }

          const double acceleration =
            (velocity[index] -
            gello_velocity_[index]) / dt;

          if (
            std::abs(acceleration) >
            maximum_gello_acceleration_)
          {
            latchStop(
              "Excessive GELLO acceleration/drop detected");
            return;
          }
        }

        gello_velocity_ = velocity;
      }
    }

    q_gello_ = current;
    last_gello_time_ = timestamp;
    have_gello_ = true;
  }

  void robotCallback(
    const sensor_msgs::msg::JointState::SharedPtr message)
  {
    if (
      message->position.size() < DOF ||
      message->velocity.size() < DOF)
    {
      latchStop("Invalid /q_robot state length");
      return;
    }

    for (std::size_t index = 0; index < DOF; ++index) {
      if (
        !std::isfinite(message->position[index]) ||
        !std::isfinite(message->velocity[index]))
      {
        latchStop("Nonfinite UR state");
        return;
      }

      q_robot_[index] = message->position[index];
      qd_robot_[index] = message->velocity[index];
    }

    last_robot_time_ = now();
    have_robot_ = true;
  }

  void manipulabilityCallback(
    const std_msgs::msg::Float64::SharedPtr message)
  {
    if (!std::isfinite(message->data)) {
      latchStop("Invalid manipulability");
      return;
    }

    manipulability_ = message->data;
    have_manipulability_ = true;
  }

  void armService(
    const std::shared_ptr<
      std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<
      std_srvs::srv::SetBool::Response> response)
  {
    if (!request->data) {
      armed_ = false;
      publishZero();
      setDriverEnabled(false);
      previous_command_.fill(0.0);

      response->success = true;
      response->message = "Controller disarmed.";

      publishStatus("DISARMED");
      return;
    }

    if (stop_latched_) {
      response->success = false;
      response->message =
        "Cannot arm: software stop is latched.";
      return;
    }

    if (!inputsFresh()) {
      response->success = false;
      response->message =
        "Cannot arm: GELLO or UR state is stale.";
      return;
    }

    if (
      have_manipulability_ &&
      manipulability_ <=
      singularity_stop_threshold_)
    {
      response->success = false;
      response->message =
        "Cannot arm near a kinematic singularity.";
      return;
    }

    const double error =
      maximumTrackingError();

    if (error > alignment_tolerance_) {
      response->success = false;
      response->message =
        "Cannot arm: GELLO/UR alignment error = " +
        std::to_string(error) + " rad.";
      return;
    }

    if (!withinJointLimits()) {
      response->success = false;
      response->message =
        "Cannot arm: UR joint is outside safe limits.";
      return;
    }

    previous_command_.fill(0.0);
    armed_ = true;

    /*
     * Enable the driver only after all bridge checks pass.
     */
    setDriverEnabled(true);

    response->success = true;
    response->message = "GELLO teleoperation armed.";

    publishStatus("ARMED");
  }

  void resetStopService(
    const std::shared_ptr<
      std_srvs::srv::Trigger::Request>,
    std::shared_ptr<
      std_srvs::srv::Trigger::Response> response)
  {
    armed_ = false;
    stop_latched_ = false;
    previous_command_.fill(0.0);
    gello_velocity_.fill(0.0);

    publishZero();
    setDriverEnabled(false);

    response->success = true;
    response->message =
      "Software stop reset. Controller remains disarmed.";

    publishStatus("STOP_RESET_DISARMED");
  }

  void controlCallback()
  {
    publishArmedState();

    if (stop_latched_ || !armed_) {
      publishZero();
      return;
    }

    if (!inputsFresh()) {
      latchStop("Input watchdog timeout");
      return;
    }

    if (!withinJointLimits()) {
      latchStop("UR joint limit violation");
      return;
    }

    const double tracking_error =
      maximumTrackingError();

    if (tracking_error > maximum_tracking_error_) {
      latchStop("Excessive GELLO/UR tracking error");
      return;
    }

    if (
      have_manipulability_ &&
      manipulability_ <= singularity_stop_threshold_)
    {
      latchStop("Critical singularity proximity");
      return;
    }

    double singularity_scale = 1.0;

    if (
      have_manipulability_ &&
      manipulability_ < singularity_slow_threshold_)
    {
      singularity_scale =
        (manipulability_ -
        singularity_stop_threshold_) /
        (singularity_slow_threshold_ -
        singularity_stop_threshold_);

      singularity_scale =
        std::clamp(
        singularity_scale,
        0.0,
        1.0);
    }

    std::array<double, DOF> requested{};

    for (std::size_t index = 0; index < DOF; ++index) {
      const double position_error =
        q_gello_[index] -
        q_robot_[index];

      requested[index] =
        position_gain_ * position_error;

      requested[index] =
        std::clamp(
        requested[index],
        -maximum_velocity_[index],
        maximum_velocity_[index]);

      requested[index] *= singularity_scale;

      const double safe_lower_limit =
        joint_lower_limits_[index] +
        joint_limit_margin_;

      const double safe_upper_limit =
        joint_upper_limits_[index] -
        joint_limit_margin_;

      if (
        q_robot_[index] <= safe_lower_limit &&
        requested[index] < 0.0)
      {
        requested[index] = 0.0;
      }

      if (
        q_robot_[index] >= safe_upper_limit &&
        requested[index] > 0.0)
      {
        requested[index] = 0.0;
      }
    }

    /*
     * Per-cycle acceleration limiter.
     */
    const double dt =
      1.0 / control_rate_hz_;

    std::array<double, DOF> limited{};

    for (std::size_t index = 0; index < DOF; ++index) {
      const double maximum_delta =
        maximum_acceleration_[index] * dt;

      limited[index] =
        std::clamp(
        requested[index],
        previous_command_[index] - maximum_delta,
        previous_command_[index] + maximum_delta);
    }

    previous_command_ = limited;
    publishCommand(limited);
  }

  bool inputsFresh() const
  {
    if (!have_gello_ || !have_robot_) {
      return false;
    }

    const double gello_age =
      (now() - last_gello_time_).seconds();

    const double robot_age =
      (now() - last_robot_time_).seconds();

    return
      gello_age >= 0.0 &&
      robot_age >= 0.0 &&
      gello_age <= gello_timeout_sec_ &&
      robot_age <= robot_timeout_sec_;
  }

  bool withinJointLimits() const
  {
    for (std::size_t index = 0; index < DOF; ++index) {
      if (
        q_robot_[index] <
        joint_lower_limits_[index] ||
        q_robot_[index] >
        joint_upper_limits_[index])
      {
        return false;
      }
    }

    return true;
  }

  double maximumTrackingError() const
  {
    std::array<double, DOF> errors{};

    for (std::size_t index = 0; index < DOF; ++index) {
      errors[index] =
        q_gello_[index] -
        q_robot_[index];
    }

    return maximumAbsolute(errors);
  }

  void latchStop(const std::string & reason)
  {
    const bool was_latched = stop_latched_;

    armed_ = false;
    stop_latched_ = true;
    previous_command_.fill(0.0);

    /*
     * The zero qdot is published first, then the driver-level latched stop.
     */
    publishZero();
    setDriverEnabled(false);

    std_msgs::msg::Bool stop_message;
    stop_message.data = true;
    pub_driver_stop_->publish(stop_message);

    if (!was_latched) {
      RCLCPP_ERROR(
        get_logger(),
        "SOFTWARE STOP LATCHED: %s",
        reason.c_str());

      publishStatus(
        "STOP_LATCHED: " + reason);
    }
  }

  void publishCommand(
    const std::array<double, DOF> & command)
  {
    std_msgs::msg::Float64MultiArray message;

    message.data.assign(
      command.begin(),
      command.end());

    pub_qdot_->publish(message);
  }

  void publishZero()
  {
    publishCommand(
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  }

  void setDriverEnabled(bool enabled)
  {
    std_msgs::msg::Bool message;
    message.data = enabled;

    pub_driver_enable_->publish(message);
  }

  void publishArmedState()
  {
    std_msgs::msg::Bool message;
    message.data = armed_ && !stop_latched_;

    pub_armed_->publish(message);
  }

  void publishStatus(const std::string & status)
  {
    std_msgs::msg::String message;
    message.data = status;

    pub_status_->publish(message);
  }

  double control_rate_hz_{100.0};
  double position_gain_{1.5};
  double maximum_tracking_error_{0.30};
  double alignment_tolerance_{0.05};

  double maximum_gello_step_{0.25};
  double maximum_gello_velocity_{2.0};
  double maximum_gello_acceleration_{20.0};

  double gello_timeout_sec_{0.10};
  double robot_timeout_sec_{0.05};

  double singularity_slow_threshold_{0.020};
  double singularity_stop_threshold_{0.018};

  double joint_limit_margin_{0.10};

  std::array<double, DOF> maximum_velocity_{};
  std::array<double, DOF> maximum_acceleration_{};
  std::array<double, DOF> joint_lower_limits_{};
  std::array<double, DOF> joint_upper_limits_{};

  std::array<double, DOF> q_gello_{};
  std::array<double, DOF> q_robot_{};
  std::array<double, DOF> qd_robot_{};
  std::array<double, DOF> gello_velocity_{};
  std::array<double, DOF> previous_command_{};

  rclcpp::Time last_gello_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_robot_time_{0, 0, RCL_ROS_TIME};

  double manipulability_{
    std::numeric_limits<double>::infinity()};

  bool have_gello_{false};
  bool have_robot_{false};
  bool have_manipulability_{false};

  bool armed_{false};
  bool stop_latched_{false};

  rclcpp::Subscription<
    std_msgs::msg::Float64MultiArray>::SharedPtr
  sub_gello_;

  rclcpp::Subscription<
    sensor_msgs::msg::JointState>::SharedPtr
  sub_robot_;

  rclcpp::Subscription<
    std_msgs::msg::Float64>::SharedPtr
  sub_manipulability_;

  rclcpp::Publisher<
    std_msgs::msg::Float64MultiArray>::SharedPtr
  pub_qdot_;

  rclcpp::Publisher<
    std_msgs::msg::Bool>::SharedPtr
  pub_driver_enable_;

  rclcpp::Publisher<
    std_msgs::msg::Bool>::SharedPtr
  pub_driver_stop_;

  rclcpp::Publisher<
    std_msgs::msg::Bool>::SharedPtr
  pub_armed_;

  rclcpp::Publisher<
    std_msgs::msg::String>::SharedPtr
  pub_status_;

  rclcpp::Service<
    std_srvs::srv::SetBool>::SharedPtr
  arm_service_;

  rclcpp::Service<
    std_srvs::srv::Trigger>::SharedPtr
  reset_service_;

  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace ur_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node =
      std::make_shared<
      ur_pkg::GelloUrSafetyController>();

    rclcpp::spin(node);
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(
      rclcpp::get_logger(
        "gello_ur_safety_controller"),
      "Fatal error: %s",
      exception.what());
  }

  rclcpp::shutdown();
  return 0;
}