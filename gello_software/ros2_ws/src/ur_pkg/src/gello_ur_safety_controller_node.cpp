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
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ur_pkg
{

namespace
{

constexpr std::size_t DOF = 6;
constexpr double TWO_PI = 2.0 * M_PI;

using JointArray = std::array<double, DOF>;

JointArray toArray(
  const std::vector<double> & values,
  const std::string & parameter_name)
{
  if (values.size() != DOF) {
    throw std::invalid_argument(
            parameter_name + " must contain exactly six values.");
  }

  JointArray output{};
  std::copy(values.begin(), values.end(), output.begin());

  return output;
}

bool allFinite(const JointArray & values)
{
  return std::all_of(
    values.begin(),
    values.end(),
    [](double value) {
      return std::isfinite(value);
    });
}


double maximumAbsolute(const JointArray & values)
{
  double result = 0.0;

  for (const double value : values) {
    result = std::max(result, std::abs(value));
  }

  return result;
}

double clampUnit(double value)
{
  return std::clamp(value, 0.0, 1.0);
}

}  // namespace


class GelloUrSafetyController : public rclcpp::Node
{
public:
  GelloUrSafetyController()
  : Node("gello_ur_safety_controller")
  {
    declareAndReadParameters();
    validateParameters();

    createRosInterfaces();

    previous_command_.fill(0.0);
    resetGelloEstimator();

    last_control_time_ = now();
    have_control_time_ = false;

    publishZero();
    setDriverEnabled(false);
    publishArmedState();
    publishStatus("DISARMED");

    RCLCPP_WARN(
      get_logger(),
      "GELLO safety controller started DISARMED. "
      "Dynamic drop detection will become active only after warm-up "
      "and successful arming.");

    RCLCPP_INFO(
      get_logger(),
      "GELLO warm-up: %zu samples; velocity filter alpha: %.3f; "
      "dynamic violations before stop: %zu.",
      gello_warmup_samples_,
      gello_velocity_filter_alpha_,
      dynamic_violation_count_limit_);

    if (!enable_singularity_protection_) {
      RCLCPP_WARN(
        get_logger(),
        "Singularity protection is disabled. Enable it only after "
        "characterizing /ur_manipulability for the actual UR5e workspace.");
    }
  }

  ~GelloUrSafetyController() override
  {
    /*
     * These messages are best-effort. The independent watchdog in
     * ur_driver_node must still stop the robot if this process disappears.
     */
    publishZero();
    setDriverEnabled(false);
  }

private:
  // ==========================================================================
  // Initialization
  // ==========================================================================

  void declareAndReadParameters()
  {
    control_rate_hz_ =
      declare_parameter<double>(
      "control_rate_hz",
      100.0);

    position_gain_ =
      declare_parameter<double>(
      "position_gain",
      1.5);

    alignment_tolerance_ =
      declare_parameter<double>(
      "alignment_tolerance",
      0.05);

    maximum_tracking_error_ =
      declare_parameter<double>(
      "maximum_tracking_error",
      0.30);

    gello_timeout_sec_ =
      declare_parameter<double>(
      "gello_timeout_sec",
      0.15);

    robot_timeout_sec_ =
      declare_parameter<double>(
      "robot_timeout_sec",
      0.10);

    manipulability_timeout_sec_ =
      declare_parameter<double>(
      "manipulability_timeout_sec",
      0.20);

    minimum_gello_dt_sec_ =
      declare_parameter<double>(
      "minimum_gello_dt_sec",
      0.005);

    maximum_gello_dt_sec_ =
      declare_parameter<double>(
      "maximum_gello_dt_sec",
      0.20);

    gello_warmup_samples_ =
      static_cast<std::size_t>(
      declare_parameter<int>(
        "gello_warmup_samples",
        20));

    gello_velocity_filter_alpha_ =
      declare_parameter<double>(
      "gello_velocity_filter_alpha",
      0.25);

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

    dynamic_violation_count_limit_ =
      static_cast<std::size_t>(
      declare_parameter<int>(
        "dynamic_violation_count_limit",
        3));

    enable_singularity_protection_ =
      declare_parameter<bool>(
      "enable_singularity_protection",
      false);

    require_manipulability_for_arming_ =
      declare_parameter<bool>(
      "require_manipulability_for_arming",
      false);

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
     * Replace these broad defaults with workcell-specific safe limits.
     * Software limits do not replace the safety configuration in PolyScope.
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
  }

  void validateParameters() const
  {
    if (control_rate_hz_ <= 0.0) {
      throw std::invalid_argument(
              "control_rate_hz must be positive.");
    }

    if (position_gain_ <= 0.0) {
      throw std::invalid_argument(
              "position_gain must be positive.");
    }

    if (alignment_tolerance_ <= 0.0) {
      throw std::invalid_argument(
              "alignment_tolerance must be positive.");
    }

    if (maximum_tracking_error_ <= alignment_tolerance_) {
      throw std::invalid_argument(
              "maximum_tracking_error must be greater than "
              "alignment_tolerance.");
    }

    if (
      gello_timeout_sec_ <= 0.0 ||
      robot_timeout_sec_ <= 0.0 ||
      manipulability_timeout_sec_ <= 0.0)
    {
      throw std::invalid_argument(
              "All watchdog timeouts must be positive.");
    }

    if (
      minimum_gello_dt_sec_ <= 0.0 ||
      maximum_gello_dt_sec_ <= minimum_gello_dt_sec_)
    {
      throw std::invalid_argument(
              "Invalid GELLO sampling interval limits.");
    }

    if (gello_warmup_samples_ < 2) {
      throw std::invalid_argument(
              "gello_warmup_samples must be at least 2.");
    }

    if (
      gello_velocity_filter_alpha_ <= 0.0 ||
      gello_velocity_filter_alpha_ > 1.0)
    {
      throw std::invalid_argument(
              "gello_velocity_filter_alpha must be in (0, 1].");
    }

    if (
      maximum_gello_step_ <= 0.0 ||
      maximum_gello_velocity_ <= 0.0 ||
      maximum_gello_acceleration_ <= 0.0)
    {
      throw std::invalid_argument(
              "GELLO dynamic limits must be positive.");
    }

    if (dynamic_violation_count_limit_ < 1) {
      throw std::invalid_argument(
              "dynamic_violation_count_limit must be at least 1.");
    }

    if (
      enable_singularity_protection_ &&
      (
        singularity_stop_threshold_ < 0.0 ||
        singularity_slow_threshold_ <=
        singularity_stop_threshold_
      ))
    {
      throw std::invalid_argument(
              "Invalid singularity thresholds.");
    }

    if (joint_limit_margin_ < 0.0) {
      throw std::invalid_argument(
              "joint_limit_margin cannot be negative.");
    }

    if (
      !allFinite(maximum_velocity_) ||
      !allFinite(maximum_acceleration_) ||
      !allFinite(joint_lower_limits_) ||
      !allFinite(joint_upper_limits_))
    {
      throw std::invalid_argument(
              "A joint parameter contains a nonfinite value.");
    }

    for (std::size_t index = 0; index < DOF; ++index) {
      if (maximum_velocity_[index] <= 0.0) {
        throw std::invalid_argument(
                "maximum_velocity must be positive at index " +
                std::to_string(index) + ".");
      }

      if (maximum_acceleration_[index] <= 0.0) {
        throw std::invalid_argument(
                "maximum_acceleration must be positive at index " +
                std::to_string(index) + ".");
      }

      if (
        joint_lower_limits_[index] >=
        joint_upper_limits_[index])
      {
        throw std::invalid_argument(
                "Invalid joint limits at index " +
                std::to_string(index) + ".");
      }

      const double available_range =
        joint_upper_limits_[index] -
        joint_lower_limits_[index];

      if (2.0 * joint_limit_margin_ >= available_range) {
        throw std::invalid_argument(
                "joint_limit_margin consumes the full range at index " +
                std::to_string(index) + ".");
      }
    }
  }

  void createRosInterfaces()
  {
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
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        period),
      std::bind(
        &GelloUrSafetyController::controlCallback,
        this));
  }

  // ==========================================================================
  // GELLO state processing
  // ==========================================================================

  void gelloCallback(
    const std_msgs::msg::Float64MultiArray::SharedPtr message)
  {
    if (message->data.size() != DOF) {
      handleInputFault("Invalid /q_gello length");
      return;
    }

    JointArray current{};

    for (std::size_t index = 0; index < DOF; ++index) {
      current[index] = message->data[index];
    }

    if (!allFinite(current)) {
      handleInputFault("Nonfinite GELLO position");
      return;
    }

    const rclcpp::Time timestamp = now();

    /*
     * First valid sample establishes the derivative baseline.
     */
    if (!have_gello_) {
      q_gello_ = current;
      last_gello_time_ = timestamp;
      have_gello_ = true;

      resetGelloEstimator();
      gello_warmup_count_ = 1;

      return;
    }

    const double dt =
      (timestamp - last_gello_time_).seconds();

    /*
     * A stale or otherwise unsuitable interval invalidates derivative
     * history. Accept the new position as the new baseline, but do not
     * derive velocity or acceleration across the gap.
     */
    if (
      dt < minimum_gello_dt_sec_ ||
      dt > maximum_gello_dt_sec_)
    {
      q_gello_ = current;
      last_gello_time_ = timestamp;

      resetGelloEstimator();
      gello_warmup_count_ = 1;

      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Reset GELLO derivative estimator because dt=%.6f s "
        "is outside [%.6f, %.6f] s.",
        dt,
        minimum_gello_dt_sec_,
        maximum_gello_dt_sec_);

      return;
    }

    JointArray raw_velocity{};
    JointArray filtered_velocity{};
    JointArray filtered_acceleration{};

    bool step_violation = false;
    bool velocity_violation = false;
    bool acceleration_violation = false;

	for (std::size_t index = 0; index < DOF; ++index) {
		const double step =
		  shortestAngularDifference(
			current[index],
			q_gello_[index]);
	  
		raw_velocity[index] = step / dt;
	  
		if (std::abs(step) > maximum_gello_step_) {
		  step_violation = true;
		}
	  
		if (have_gello_velocity_estimate_) {
		  filtered_velocity[index] =
			gello_velocity_filter_alpha_ *
			raw_velocity[index] +
			(1.0 - gello_velocity_filter_alpha_) *
			gello_velocity_[index];
	  
		  filtered_acceleration[index] =
			(filtered_velocity[index] -
			gello_velocity_[index]) / dt;
		} else {
		  filtered_velocity[index] =
			raw_velocity[index];
	  
		  filtered_acceleration[index] = 0.0;
		}
	  
		if (
		  std::abs(filtered_velocity[index]) >
		  maximum_gello_velocity_)
		{
		  velocity_violation = true;
		}
	  
		if (
		  have_gello_velocity_estimate_ &&
		  gello_warmup_complete_ &&
		  std::abs(filtered_acceleration[index]) >
		  maximum_gello_acceleration_)
		{
		  acceleration_violation = true;
		}
	}

    q_gello_ = current;
    last_gello_time_ = timestamp;

    gello_velocity_ = filtered_velocity;
    gello_acceleration_ = filtered_acceleration;
    have_gello_velocity_estimate_ = true;

    if (!gello_warmup_complete_) {
      ++gello_warmup_count_;

      if (gello_warmup_count_ >= gello_warmup_samples_) {
        gello_warmup_complete_ = true;
        dynamic_violation_count_ = 0;

        RCLCPP_INFO(
          get_logger(),
          "GELLO dynamic estimator warm-up completed after %zu samples.",
          gello_warmup_count_);
      }

      /*
       * Position and freshness are valid during warm-up, but dynamic
       * drop detection does not latch a stop.
       */
      return;
    }

    /*
     * Dynamic violations are monitored continuously, but only latch a
     * software stop while armed. Before arming, they are reported and
     * counted without corrupting controller state.
     */
    if (
      step_violation ||
      velocity_violation ||
      acceleration_violation)
    {
      ++dynamic_violation_count_;

      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        1000,
        "GELLO dynamic limit violation %zu/%zu: "
        "step=%s, velocity=%s, acceleration=%s.",
        dynamic_violation_count_,
        dynamic_violation_count_limit_,
        step_violation ? "true" : "false",
        velocity_violation ? "true" : "false",
        acceleration_violation ? "true" : "false");

      if (
        armed_ &&
        dynamic_violation_count_ >=
        dynamic_violation_count_limit_)
      {
        if (step_violation) {
          latchStop(
            "GELLO discontinuity/drop detected");
        } else if (velocity_violation) {
          latchStop(
            "Excessive GELLO velocity/drop detected");
        } else {
          latchStop(
            "Excessive GELLO acceleration/drop detected");
        }
      }
    } else {
      dynamic_violation_count_ = 0;
    }
  }

	JointArray trackingErrors() const
	{
		JointArray errors{};

		for (std::size_t index = 0; index < DOF; ++index) {
			errors[index] =
			shortestAngularDifference(
				q_gello_[index],
				q_robot_[index]);
		}

		return errors;
	}

  void resetGelloEstimator()
  {
    gello_velocity_.fill(0.0);
    gello_acceleration_.fill(0.0);

    have_gello_velocity_estimate_ = false;
    gello_warmup_complete_ = false;
    gello_warmup_count_ = 0;
    dynamic_violation_count_ = 0;
  }

  // ==========================================================================
  // UR state and manipulability
  // ==========================================================================

  void robotCallback(
    const sensor_msgs::msg::JointState::SharedPtr message)
  {
    if (
      message->position.size() < DOF ||
      message->velocity.size() < DOF)
    {
      handleInputFault(
        "Invalid /q_robot state length");
      return;
    }

    JointArray position{};
    JointArray velocity{};

    for (std::size_t index = 0; index < DOF; ++index) {
      position[index] = message->position[index];
      velocity[index] = message->velocity[index];
    }

    if (
      !allFinite(position) ||
      !allFinite(velocity))
    {
      handleInputFault("Nonfinite UR state");
      return;
    }

    q_robot_ = position;
    qd_robot_ = velocity;

    last_robot_time_ = now();
    have_robot_ = true;
  }

  void manipulabilityCallback(
    const std_msgs::msg::Float64::SharedPtr message)
  {
    if (!std::isfinite(message->data)) {
      if (armed_ && enable_singularity_protection_) {
        latchStop("Invalid manipulability");
      } else {
        RCLCPP_WARN(
          get_logger(),
          "Ignoring nonfinite manipulability while disarmed.");
      }

      have_manipulability_ = false;
      return;
    }

    manipulability_ = message->data;
    last_manipulability_time_ = now();
    have_manipulability_ = true;
  }

  // ==========================================================================
  // Services
  // ==========================================================================

  void armService(
    const std::shared_ptr<
      std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<
      std_srvs::srv::SetBool::Response> response)
  {
    if (!request->data) {
      disarm("Service request");

      response->success = true;
      response->message = "Controller disarmed.";

      return;
    }

    if (stop_latched_) {
      response->success = false;
      response->message =
        "Cannot arm: software stop is latched. "
        "Call /gello/reset_stop first.";

      return;
    }

    if (!inputsFresh()) {
      response->success = false;
      response->message =
        "Cannot arm: GELLO or UR state is unavailable or stale.";

      return;
    }

    if (!gello_warmup_complete_) {
      response->success = false;
      response->message =
        "Cannot arm: GELLO derivative estimator is still warming up.";

      return;
    }

    if (
      dynamic_violation_count_ != 0)
    {
      response->success = false;
      response->message =
        "Cannot arm: recent GELLO dynamic-limit violation.";

      return;
    }

    if (!withinHardJointLimits()) {
      response->success = false;
      response->message =
        "Cannot arm: UR joint is outside configured hard limits.";

      return;
    }

    const JointArray alignment_errors =
  trackingErrors();

	const double alignment_error =
	maximumAbsolute(alignment_errors);

	RCLCPP_INFO(
	get_logger(),
	"Wrapped GELLO/UR alignment errors "
	"[%.6f, %.6f, %.6f, %.6f, %.6f, %.6f]; "
	"maximum=%.6f",
	alignment_errors[0],
	alignment_errors[1],
	alignment_errors[2],
	alignment_errors[3],
	alignment_errors[4],
	alignment_errors[5],
	alignment_error);

    if (alignment_error > alignment_tolerance_) {
      response->success = false;
      response->message =
        "Cannot arm: GELLO/UR alignment error = " +
        std::to_string(alignment_error) +
        " rad; tolerance = " +
        std::to_string(alignment_tolerance_) +
        " rad.";

      return;
    }

    if (
      enable_singularity_protection_ ||
      require_manipulability_for_arming_)
    {
      if (!manipulabilityFresh()) {
        response->success = false;
        response->message =
          "Cannot arm: manipulability is unavailable or stale.";

        return;
      }

      if (
        manipulability_ <=
        singularity_stop_threshold_)
      {
        response->success = false;
        response->message =
          "Cannot arm: manipulability " +
          std::to_string(manipulability_) +
          " is below stop threshold " +
          std::to_string(singularity_stop_threshold_) +
          ".";

        return;
      }
    }

    previous_command_.fill(0.0);
    last_control_time_ = now();
    have_control_time_ = true;

    armed_ = true;

    setDriverEnabled(true);
    publishArmedState();
    publishStatus("ARMED");

    response->success = true;
    response->message =
      "GELLO teleoperation armed.";

    RCLCPP_WARN(
      get_logger(),
      "GELLO teleoperation ARMED. "
      "Initial alignment error: %.6f rad; manipulability: %.8f.",
      alignment_error,
      manipulability_);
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

    /*
     * Restart conditioning from the next GELLO interval. This prevents
     * stale derivative history from immediately retriggering the stop.
     */
    resetGelloEstimator();

    if (have_gello_) {
      gello_warmup_count_ = 1;
    }

    have_control_time_ = false;

    publishZero();
    setDriverEnabled(false);
    publishArmedState();
    publishStatus("STOP_RESET_DISARMED");

    response->success = true;
    response->message =
      "Software stop reset. Controller remains disarmed; "
      "wait for GELLO warm-up, align GELLO with UR5e, then arm again.";

    RCLCPP_WARN(
      get_logger(),
      "Software stop reset. Controller remains DISARMED.");
  }

  // ==========================================================================
  // Control loop
  // ==========================================================================

  void controlCallback()
  {
    publishArmedState();

    if (stop_latched_ || !armed_) {
      previous_command_.fill(0.0);
      publishZero();
      return;
    }

    if (!inputsFresh()) {
      latchStop("Input watchdog timeout");
      return;
    }

    if (!gello_warmup_complete_) {
      latchStop(
        "GELLO estimator lost initialization");
      return;
    }

    if (!withinHardJointLimits()) {
      latchStop("UR hard joint-limit violation");
      return;
    }

    const double tracking_error =
      maximumTrackingError();

    if (
      tracking_error >
      maximum_tracking_error_)
    {
      latchStop(
        "Excessive GELLO/UR tracking error: " +
        std::to_string(tracking_error) +
        " rad");
      return;
    }

    double singularity_scale = 1.0;

    if (enable_singularity_protection_) {
      if (!manipulabilityFresh()) {
        latchStop(
          "Manipulability watchdog timeout");
        return;
      }

      if (
        manipulability_ <=
        singularity_stop_threshold_)
      {
        latchStop(
          "Critical singularity proximity: " +
          std::to_string(manipulability_));
        return;
      }

      if (
        manipulability_ <
        singularity_slow_threshold_)
      {
        singularity_scale =
          (manipulability_ -
          singularity_stop_threshold_) /
          (singularity_slow_threshold_ -
          singularity_stop_threshold_);

        singularity_scale =
          clampUnit(singularity_scale);
      }
    }

    JointArray requested{};

    for (std::size_t index = 0; index < DOF; ++index) {
		const double position_error =
		shortestAngularDifference(
			q_gello_[index],
			q_robot_[index]);

		requested[index] =
			position_gain_ * position_error;

		requested[index] =
			std::clamp(
			requested[index],
			-maximum_velocity_[index],
			maximum_velocity_[index]);

		requested[index] *= singularity_scale;

		applySoftJointLimit(
			index,
			requested[index]);
    }

    const double control_dt =
      calculateControlDt();

    JointArray limited{};

    for (std::size_t index = 0; index < DOF; ++index) {
      const double maximum_delta =
        maximum_acceleration_[index] *
        control_dt;

      limited[index] =
        std::clamp(
        requested[index],
        previous_command_[index] -
        maximum_delta,
        previous_command_[index] +
        maximum_delta);

      /*
       * Apply the velocity bound again after acceleration limiting.
       */
      limited[index] =
        std::clamp(
        limited[index],
        -maximum_velocity_[index],
        maximum_velocity_[index]);
    }

    previous_command_ = limited;
    publishCommand(limited);
  }

  double calculateControlDt()
  {
    const rclcpp::Time current_time = now();

    const double nominal_dt =
      1.0 / control_rate_hz_;

    if (!have_control_time_) {
      last_control_time_ = current_time;
      have_control_time_ = true;
      return nominal_dt;
    }

    const double measured_dt =
      (current_time - last_control_time_).seconds();

    last_control_time_ = current_time;

    /*
     * Clamp timer jitter so one delayed callback cannot permit a large
     * command step through the acceleration limiter.
     */
    return std::clamp(
      measured_dt,
      0.25 * nominal_dt,
      2.0 * nominal_dt);
  }

  void applySoftJointLimit(
    std::size_t index,
    double & command) const
  {
    const double lower_soft_limit =
      joint_lower_limits_[index] +
      joint_limit_margin_;

    const double upper_soft_limit =
      joint_upper_limits_[index] -
      joint_limit_margin_;

    if (
      q_robot_[index] <= lower_soft_limit &&
      command < 0.0)
    {
      command = 0.0;
    }

    if (
      q_robot_[index] >= upper_soft_limit &&
      command > 0.0)
    {
      command = 0.0;
    }
  }

  // ==========================================================================
  // State checks
  // ==========================================================================

  bool inputsFresh() const
  {
    if (!have_gello_ || !have_robot_) {
      return false;
    }

    const rclcpp::Time current_time = now();

    const double gello_age =
      (current_time - last_gello_time_).seconds();

    const double robot_age =
      (current_time - last_robot_time_).seconds();

    return
      gello_age >= 0.0 &&
      robot_age >= 0.0 &&
      gello_age <= gello_timeout_sec_ &&
      robot_age <= robot_timeout_sec_;
  }

  bool manipulabilityFresh() const
  {
    if (!have_manipulability_) {
      return false;
    }

    const double age =
      (now() -
      last_manipulability_time_).seconds();

    return
      age >= 0.0 &&
      age <= manipulability_timeout_sec_;
  }

  bool withinHardJointLimits() const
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

	/**
	* Wrap an angle to [-pi, pi).
	*/
	double wrapToPi(double angle)
	{
		return std::remainder(angle, TWO_PI);
	}

	/**
	* Return the shortest signed angular displacement from `from` to `to`.
	*
	* Positive output means increasing the angle from `from` reaches `to`
	* through the shortest angular path.
	*/
	double shortestAngularDifference(
	double to,
	double from)
	{
		return wrapToPi(to - from);
	}

	double maximumTrackingError() const
	{
		return maximumAbsolute(trackingErrors());
	}

	return maximumAbsolute(errors);
	}

  // ==========================================================================
  // Fault handling
  // ==========================================================================

  void handleInputFault(const std::string & reason)
  {
    if (armed_) {
      latchStop(reason);
      return;
    }

    RCLCPP_WARN_THROTTLE(
      get_logger(),
      *get_clock(),
      2000,
      "Input fault while disarmed: %s",
      reason.c_str());
  }

  void disarm(const std::string & reason)
  {
    armed_ = false;
    previous_command_.fill(0.0);
    have_control_time_ = false;

    publishZero();
    setDriverEnabled(false);
    publishArmedState();
    publishStatus("DISARMED: " + reason);

    RCLCPP_WARN(
      get_logger(),
      "Controller DISARMED: %s",
      reason.c_str());
  }

  void latchStop(const std::string & reason)
  {
    if (stop_latched_) {
      publishZero();
      setDriverEnabled(false);
      return;
    }

    armed_ = false;
    stop_latched_ = true;

    previous_command_.fill(0.0);
    have_control_time_ = false;

    /*
     * Publish zero first, then disable and latch the driver stop.
     * ur_driver_node must also have an independent command watchdog.
     */
    publishZero();
    setDriverEnabled(false);

    std_msgs::msg::Bool stop_message;
    stop_message.data = true;
    pub_driver_stop_->publish(stop_message);

    publishArmedState();
    publishStatus(
      "STOP_LATCHED: " + reason);

    RCLCPP_ERROR(
      get_logger(),
      "SOFTWARE STOP LATCHED: %s",
      reason.c_str());
  }

  // ==========================================================================
  // Publishers
  // ==========================================================================

  void publishCommand(
    const JointArray & command)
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
    message.data =
      armed_ && !stop_latched_;

    pub_armed_->publish(message);
  }

  void publishStatus(
    const std::string & status)
  {
    std_msgs::msg::String message;
    message.data = status;

    pub_status_->publish(message);
  }

  // ==========================================================================
  // Parameters
  // ==========================================================================

  double control_rate_hz_{100.0};
  double position_gain_{1.5};

  double alignment_tolerance_{0.05};
  double maximum_tracking_error_{0.30};

  double gello_timeout_sec_{0.15};
  double robot_timeout_sec_{0.10};
  double manipulability_timeout_sec_{0.20};

  double minimum_gello_dt_sec_{0.005};
  double maximum_gello_dt_sec_{0.20};

  std::size_t gello_warmup_samples_{20};
  double gello_velocity_filter_alpha_{0.25};

  double maximum_gello_step_{0.25};
  double maximum_gello_velocity_{2.0};
  double maximum_gello_acceleration_{20.0};

  std::size_t dynamic_violation_count_limit_{3};

  bool enable_singularity_protection_{false};
  bool require_manipulability_for_arming_{false};

  double singularity_slow_threshold_{0.020};
  double singularity_stop_threshold_{0.018};

  double joint_limit_margin_{0.10};

  JointArray maximum_velocity_{};
  JointArray maximum_acceleration_{};
  JointArray joint_lower_limits_{};
  JointArray joint_upper_limits_{};

  // ==========================================================================
  // Runtime state
  // ==========================================================================

  JointArray q_gello_{};
  JointArray q_robot_{};
  JointArray qd_robot_{};

  JointArray gello_velocity_{};
  JointArray gello_acceleration_{};

  JointArray previous_command_{};

  rclcpp::Time last_gello_time_{
    0, 0, RCL_ROS_TIME};

  rclcpp::Time last_robot_time_{
    0, 0, RCL_ROS_TIME};

  rclcpp::Time last_manipulability_time_{
    0, 0, RCL_ROS_TIME};

  rclcpp::Time last_control_time_{
    0, 0, RCL_ROS_TIME};

  double manipulability_{
    std::numeric_limits<double>::quiet_NaN()};

  bool have_gello_{false};
  bool have_robot_{false};
  bool have_manipulability_{false};

  bool have_gello_velocity_estimate_{false};
  bool gello_warmup_complete_{false};
  bool have_control_time_{false};

  std::size_t gello_warmup_count_{0};
  std::size_t dynamic_violation_count_{0};

  bool armed_{false};
  bool stop_latched_{false};

  // ==========================================================================
  // ROS interfaces
  // ==========================================================================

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