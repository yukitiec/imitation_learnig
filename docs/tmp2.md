## Reference
### `act_pkg/act_pkg/evaluation_conditions.py`
```python
"""Explicit episode-to-position mapping; never infer position from order."""
from __future__ import annotations
import csv
from pathlib import Path
from .evaluation_metrics import condition


def load_positions(path: Path) -> dict[int, str]:
    positions = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            index, position = int(row['idx_episode']), row['position'].strip().lower()
            if index in positions or position not in 'abcdefgh' or len(position) != 1:
                raise ValueError(f'Invalid or duplicate episode position: {row}')
            positions[index] = position
    if set(positions) != set(range(101, 125)):
        raise ValueError('Position map must contain episodes 101 through 124 exactly')
    for group, ids, expected in [('C1', range(101,109), 'abcd'),
                                 ('C2', range(109,117), 'efgh'),
                                 ('C3', range(117,125), 'efgh')]:
        for p in expected:
            if sum(positions[i] == p for i in ids) != 2:
                raise ValueError(f'{group}: position {p} must have two episodes')
    return positions
```

### `act_pkg/act_pkg/evaluation_metrics.py`
```python
"""Shared, episode-aware evaluation metrics for UR5e policies."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import numpy as np


def hit_events(path: Path) -> dict[int, tuple[float, int]]:
    result = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            episode = int(row['idx_episode'])
            if episode in result:
                raise ValueError(f'Duplicate impact episode {episode}')
            result[episode] = (float(row['hit_time']), int(row['hit_frame_index']))
    missing = set(range(101, 125)) - set(result)
    if missing:
        raise ValueError(f'Missing impact events: {sorted(missing)}')
    return result


def condition(episode: int) -> str:
    if 101 <= episode <= 108:
        return 'C1_seen_positions_dark'
    if 109 <= episode <= 116:
        return 'C2_unseen_positions_normal'
    if 117 <= episode <= 124:
        return 'C3_unseen_positions_dark'
    raise ValueError(f'Unexpected episode: {episode}')


def quantiles(values: np.ndarray) -> dict:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError('No finite metric samples')
    return dict(count=len(a), minimum=float(a.min()), q1=float(np.quantile(a, .25)),
                median=float(np.median(a)), q3=float(np.quantile(a, .75)),
                maximum=float(a.max()), mean=float(a.mean()),
                rmse=float(np.sqrt(np.mean(a*a))))


def integrate_velocity(q0: np.ndarray, velocity: np.ndarray, times: np.ndarray) -> np.ndarray:
    velocity = np.asarray(velocity, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if velocity.shape != (len(times), 6) or not np.all(np.diff(times) > 0):
        raise ValueError('Invalid integration shape or timestamps')
    q = np.empty_like(velocity)
    q[0] = q0
    q[1:] = q0 + np.cumsum(.5*(velocity[:-1]+velocity[1:])*np.diff(times)[:, None], axis=0)
    return q


def pose_errors(q_gt: np.ndarray, q_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from act_pkg.robot.ur5e_fk import URCustom
    fk = URCustom()
    gt = np.stack([fk.compute_pose7(q) for q in q_gt])
    pred = np.stack([fk.compute_pose7(q) for q in q_pred])
    pos_mm = 1000*np.linalg.norm(pred[:, :3]-gt[:, :3], axis=1)
    qa, qb = gt[:, 3:], pred[:, 3:]
    qa = qa/np.linalg.norm(qa, axis=1, keepdims=True)
    qb = qb/np.linalg.norm(qb, axis=1, keepdims=True)
    angle_deg = np.degrees(2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), 0, 1)))
    return pos_mm, angle_deg


def compute_episode_metrics(times: np.ndarray, q_gt: np.ndarray, velocity: np.ndarray,
                            hit_time: float, velocity_target: np.ndarray | None = None) -> tuple[dict, dict]:
    q_pred = integrate_velocity(q_gt[0], velocity, times)
    pos, orient = pose_errors(q_gt, q_pred)
    angle = np.abs(q_pred-q_gt)
    series = {'joint_angle_mae_rad': angle.mean(axis=1),
              'ee_position_mm': pos, 'ee_orientation_deg': orient}
    for j in range(6):
        series[f'joint_{j}_abs_error_rad'] = angle[:, j]
    if velocity_target is not None:
        series['joint_velocity_mae_rad_s'] = np.mean(np.abs(velocity-velocity_target), axis=1)
    windows = {'overall': np.ones(len(times), dtype=bool),
               'hitting_pm2s': np.abs(times-hit_time) <= 2.0}
    if not windows['hitting_pm2s'].any():
        raise ValueError('Impact window contains no samples')
    return {window: {key: quantiles(value[mask]) for key, value in series.items()}
            for window, mask in windows.items()}, series


def read_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with (path/'data.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    times = np.asarray([float(r['time']) for r in rows])
    frames = np.asarray([int(r['frame_index']) for r in rows])
    joints = np.asarray([[float(r[f'q_robot_{j}']) for j in range(6)] for r in rows])
    if len(times) < 3 or not np.all(np.diff(times) > 0) or not np.all(np.isfinite(joints)):
        raise ValueError(f'Invalid raw episode: {path}')
    return times, frames, joints

```

### `act_pkg/act_pkg/evaluation_plots.py`
```python
"""Descriptive plots from per-frame and per-episode evaluation outputs."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def boxplot(values: dict[str, list[float]], title: str, ylabel: str, path: Path) -> None:
    labels = list(values)
    fig, ax = plt.subplots(figsize=(max(8, len(labels)*1.3), 5))
    ax.boxplot([values[label] for label in labels], tick_labels=labels, showfliers=True)
    ax.set(title=title, ylabel=ylabel)
    ax.tick_params(axis='x', labelrotation=25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
```

### `act_pkg/act_pkg/evaluation_references.py`
```python
"""Independent reference choices for imitation, reconstruction and acceleration."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

SOURCES = ('q_robot', 'q_gello')

@dataclass(frozen=True)
class ReferenceSettings:
    action_prediction: str = 'q_gello'
    joint_angle_reconstruction: str = 'q_robot'
    acceleration: str = 'q_gello'

    @classmethod
    def from_mapping(cls, mapping: dict | None) -> 'ReferenceSettings':
        mapping = mapping or {}
        if not isinstance(mapping, dict):
            raise ValueError('evaluation.references must be a mapping')
        unknown = set(mapping) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'Unknown reference settings: {sorted(unknown)}')
        result = cls(**mapping)
        for name in cls.__dataclass_fields__:
            if getattr(result, name) not in SOURCES:
                raise ValueError(f'{name} must be one of {SOURCES}')
        return result


def read_joint_sources(episode: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with (episode/'data.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 3:
        raise ValueError(f'Insufficient frames: {episode}')
    times = np.asarray([float(row['time']) for row in rows], dtype=float)
    frames = np.asarray([int(row['frame_index']) for row in rows], dtype=int)
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError(f'Invalid timestamps: {episode}')
    if not np.array_equal(frames, np.arange(len(rows))):
        raise ValueError(f'Noncontiguous frame indices: {episode}')
    sources = {}
    for source in SOURCES:
        try:
            values = np.asarray([[float(row[f'{source}_{j}']) for j in range(6)]
                                 for row in rows], dtype=float)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'Missing or invalid {source} in {episode}') from exc
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite {source}: {episode}')
        sources[source] = values
    return times, frames, sources


def reference_kinematics(sources: dict[str, np.ndarray], times: np.ndarray,
                         settings: ReferenceSettings, finite_difference,
                         lowpass_zero_phase, lowpass_hz: float | None) -> dict[str, np.ndarray]:
    result = {}
    for label, source in (('action', settings.action_prediction),
                          ('acceleration', settings.acceleration)):
        velocity = np.asarray(finite_difference(sources[source], times), dtype=float)
        if lowpass_hz is not None:
            velocity = np.asarray(lowpass_zero_phase(velocity, float(lowpass_hz),
                              1.0/np.median(np.diff(times))), dtype=float)
        result[f'{label}_velocity'] = velocity
    result['acceleration'] = np.asarray(finite_difference(result['acceleration_velocity'], times), dtype=float)
    return result
```

### `ur_pkg/src/ur_driver_node.cpp`
```cpp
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
#include <cstdint>
#include <functional>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ur_pkg {

namespace {

constexpr size_t kNumJoints = 6;
constexpr double kPi = 3.14159265358979323846;
constexpr double kForceFilterCutoffHz = 20.0;
constexpr double kMinMoveCheckElapsedSec = 0.2;

// UR RTDE robot and safety mode codes (per Universal Robots RTDE specification).
constexpr int32_t kRobotModeRunning = 7;
constexpr int32_t kSafetyModeNormal = 1;
constexpr int32_t kSafetyModeReduced = 2;

using JointArray = std::array<double, kNumJoints>;
using SteadyClock = std::chrono::steady_clock;

JointArray vectorToJointArray(const std::vector<double>& values, const std::string& param_name) {
  if (values.size() != kNumJoints) {
    throw std::invalid_argument(param_name + " must have exactly 6 entries");
  }
  JointArray result{};
  std::copy(values.begin(), values.end(), result.begin());
  return result;
}

std::vector<double> jointArrayToVector(const JointArray& joints) {
  return std::vector<double>(joints.begin(), joints.end());
}

bool areAllFinite(const JointArray& values) {
  return std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
}

double maxJointDifference(const std::vector<double>& current, const JointArray& target) {
  double max_error = 0.0;
  for (size_t i = 0; i < kNumJoints; ++i) {
    max_error = std::max(max_error, std::abs(current[i] - target[i]));
  }
  return max_error;
}

double maxAbsVelocity(const std::vector<double>& joint_velocities) {
  double max_vel = 0.0;
  for (size_t i = 0; i < kNumJoints; ++i) {
    max_vel = std::max(max_vel, std::abs(joint_velocities[i]));
  }
  return max_vel;
}

std::string formatJoints(const std::vector<double>& joints) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(3) << "[";
  for (size_t i = 0; i < std::min(joints.size(), kNumJoints); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << joints[i];
  }
  oss << "]";
  return oss.str();
}

std::string formatJoints(const JointArray& joints) {
  return formatJoints(jointArrayToVector(joints));
}

Eigen::VectorXd convertPose6ToPose7(const Eigen::VectorXd& pose6) {
  if (pose6.size() != 6) {
    throw std::runtime_error("URCustom pose6 must have size 6");
  }

  const Eigen::Vector3d rot_vec = pose6.tail<3>();
  Eigen::Quaterniond quat = Eigen::Quaterniond::Identity();
  const double angle = rot_vec.norm();
  if (angle > 1e-12) {
    quat = Eigen::Quaterniond(Eigen::AngleAxisd(angle, rot_vec / angle));
  }
  quat.normalize();

  Eigen::VectorXd pose7(7);
  pose7 << pose6(0), pose6(1), pose6(2), quat.w(), quat.x(), quat.y(), quat.z();
  return pose7;
}

const char* robotModeToString(int32_t mode) {
  switch (mode) {
    case -1: return "NO_CONTROLLER";
    case 0:  return "DISCONNECTED";
    case 1:  return "CONFIRM_SAFETY";
    case 2:  return "BOOTING";
    case 3:  return "POWER_OFF";
    case 4:  return "POWER_ON";
    case 5:  return "IDLE";
    case 6:  return "BACKDRIVE";
    case 7:  return "RUNNING";
    case 8:  return "UPDATING_FIRMWARE";
    default: return "UNKNOWN";
  }
}

const char* safetyModeToString(int32_t mode) {
  switch (mode) {
    case 1:  return "NORMAL";
    case 2:  return "REDUCED";
    case 3:  return "PROTECTIVE_STOP";
    case 4:  return "RECOVERY";
    case 5:  return "SAFEGUARD_STOP";
    case 6:  return "SYSTEM_EMERGENCY_STOP";
    case 7:  return "ROBOT_EMERGENCY_STOP";
    case 8:  return "VIOLATION";
    case 9:  return "FAULT";
    case 10: return "VALIDATE_JOINT_ID";
    case 11: return "UNDEFINED_SAFETY_MODE";
    case 12: return "AUTOMATIC_MODE_SAFEGUARD_STOP";
    case 13: return "SYSTEM_THREE_POSITION_ENABLING_STOP";
    default: return "UNKNOWN";
  }
}

}  // namespace

// Fourth-order Butterworth low-pass filter (cascaded biquads) used for /ur_ft.
class ButterworthLowPass {
public:
  ButterworthLowPass() = default;

  ButterworthLowPass(double cutoff_hz, double sample_rate_hz) {
    configure(cutoff_hz, sample_rate_hz);
  }

  void configure(double cutoff_hz, double sample_rate_hz) {
    const bool valid = std::isfinite(cutoff_hz) && std::isfinite(sample_rate_hz) &&
                       cutoff_hz > 0.0 && sample_rate_hz > 0.0 &&
                       cutoff_hz < sample_rate_hz * 0.5;
    if (!valid) {
      throw std::invalid_argument("Invalid Butterworth filter cutoff or sample rate");
    }

    const double k = std::tan(kPi * cutoff_hz / sample_rate_hz);
    constexpr double kQualityFactors[2] = {0.54119610, 1.30656296};

    for (size_t i = 0; i < sections_.size(); ++i) {
      const double denom = 1.0 + k / kQualityFactors[i] + k * k;
      auto& s = sections_[i];
      s.b0 = (k * k) / denom;
      s.b1 = 2.0 * s.b0;
      s.b2 = s.b0;
      s.a1 = 2.0 * (k * k - 1.0) / denom;
      s.a2 = (1.0 - k / kQualityFactors[i] + k * k) / denom;
      s.z1 = 0.0;
      s.z2 = 0.0;
    }
  }

  double process(double input) {
    double value = input;
    for (auto& s : sections_) {
      const double output = s.b0 * value + s.z1;
      s.z1 = s.b1 * value - s.a1 * output + s.z2;
      s.z2 = s.b2 * value - s.a2 * output;
      value = output;
    }
    return value;
  }

private:
  struct BiquadSection {
    double b0{1.0};
    double b1{0.0};
    double b2{0.0};
    double a1{0.0};
    double a2{0.0};
    double z1{0.0};
    double z2{0.0};
  };

  std::array<BiquadSection, 2> sections_{};
};

class URDriverNode final : public rclcpp::Node {
public:
  URDriverNode() : Node("ur_driver_node") {
    declareParameters();
    validateParameters();
    configureFilters();
    connectRtde();
    setupRosInterfaces();

    // Velocity control (speedJ) always starts disabled regardless of start_enabled.
    if (config_.start_enabled) {
      RCLCPP_WARN(get_logger(), "Parameter 'start_enabled' is ignored: explicit enable is required.");
    }

    if (config_.move_to_initial_on_start) {
      startup_move_pending_ = true;
      RCLCPP_INFO(
          get_logger(),
          "Startup moveJ requested to init_joints=%s (speed=%.2f rad/s, acc=%.2f rad/s^2); "
          "speedJ remains disabled.",
          formatJoints(config_.init_joints).c_str(),
          config_.initial_move_speed,
          config_.initial_move_acceleration);
    }

    publishStatus(startup_move_pending_ ? "INITIAL_MOVE_REQUESTED_DISABLED" : "INITIALIZED_DISABLED");
    publishEnabledState();
    publishMotionMode();

    const int32_t robot_mode = receive_->getRobotMode();
    const int32_t safety_mode = receive_->getSafetyMode();
    const bool script_running = control_->isProgramRunning();
    RCLCPP_INFO(
        get_logger(),
        "RTDE connected to %s at %.1f Hz | motion_mode=DISABLED | robot_mode=%d (%s) | "
        "safety_mode=%d (%s) | control_script_running=%s",
        config_.robot_ip.c_str(),
        config_.rtde_frequency_hz,
        robot_mode,
        robotModeToString(robot_mode),
        safety_mode,
        safetyModeToString(safety_mode),
        script_running ? "true" : "false");

    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / config_.rtde_frequency_hz));
    control_timer_ = create_wall_timer(period, std::bind(&URDriverNode::controlLoopTick, this));
  }

  ~URDriverNode() override {
    try {
      if (control_ && control_->isConnected()) {
        if (mode_ == MotionMode::Velocity && velocity_stream_active_) {
          control_->speedStop(config_.speedj_acceleration);
        } else if ((mode_ == MotionMode::Warmup || mode_ == MotionMode::WarmupStopping) &&
                   warmup_move_active_) {
          control_->stopJ(config_.warmup_movej_acceleration);
        } else if ((mode_ == MotionMode::Initializing || mode_ == MotionMode::InitialStopping) &&
                   initial_move_active_) {
          control_->stopJ(config_.initial_move_acceleration);
        }
        control_->stopScript();
        control_->disconnect();
      }
      if (receive_) {
        receive_->disconnect();
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "Exception during shutdown: %s", e.what());
    }
  }

private:
  enum class MotionMode {
    Disabled,
    Velocity,
    Initializing,
    InitialStopping,
    Warmup,
    WarmupStopping
  };

  enum class WarmupPhase {
    ToInitial,
    Explore,
    Return
  };

  struct Config {
    std::string robot_ip{"192.168.58.1"};
    double rtde_frequency_hz{500.0};

    // Velocity streaming (speedJ) settings
    double command_timeout_sec{0.25};
    double speedj_acceleration{0.50};
    JointArray maximum_joint_velocity{0.10, 0.10, 0.10, 0.15, 0.15, 0.15};
    bool synchronize_with_filter{true};
    bool require_fresh_command_before_enable{true};
    double filter_arm_timeout_sec{0.50};
    bool start_enabled{false};

    // Singularity protection
    bool enable_singularity_protection{false};
    double singularity_slow_threshold{0.020};
    double singularity_stop_threshold{0.018};

    // Startup initial moveJ settings
    bool move_to_initial_on_start{false};
    JointArray init_joints{3.15, 0.0, 0.0, -1.571, -4.722, 1.573};
    double initial_move_speed{0.20};
    double initial_move_acceleration{0.30};
    double initial_move_tolerance{0.01};
    double initial_move_timeout_sec{120.0};

    // IBVS warm-up settings
    bool warmup_allowed{false};
    JointArray warmup_initial_joints{-1.571, -0.69, -1.396, 4.48, -3.49, -2.1};
    double warmup_range_deg{10.0};
    double warmup_duration_sec{20.0};
    double warmup_movej_speed{0.10};
    double warmup_movej_acceleration{0.20};
    double warmup_tolerance_rad{0.01};
    int warmup_random_seed{42};
    double warmup_initial_timeout_sec{120.0};
    double warmup_random_leg_timeout_sec{30.0};
    double warmup_return_timeout_sec{120.0};

    // Motion settle / stationary thresholds
    double settle_sec{0.5};
    double stationary_velocity_rad_s{0.02};
  };

  // ---------------------------------------------------------------------------
  // Setup & Initialization
  // ---------------------------------------------------------------------------

  void declareParameters() {
    config_.robot_ip = declare_parameter<std::string>("robot_ip", config_.robot_ip);
    config_.rtde_frequency_hz = declare_parameter<double>("rtde_frequency_hz", config_.rtde_frequency_hz);

    config_.command_timeout_sec = declare_parameter<double>("command_timeout_sec", config_.command_timeout_sec);
    config_.speedj_acceleration = declare_parameter<double>("speedj_acceleration", config_.speedj_acceleration);
    config_.maximum_joint_velocity = vectorToJointArray(
        declare_parameter<std::vector<double>>(
            "maximum_joint_velocity", {0.10, 0.10, 0.10, 0.15, 0.15, 0.15}),
        "maximum_joint_velocity");

    config_.synchronize_with_filter =
        declare_parameter<bool>("synchronize_with_filter", config_.synchronize_with_filter);
    config_.require_fresh_command_before_enable =
        declare_parameter<bool>("require_fresh_command_before_enable", config_.require_fresh_command_before_enable);
    config_.filter_arm_timeout_sec =
        declare_parameter<double>("filter_arm_timeout_sec", config_.filter_arm_timeout_sec);
    config_.start_enabled = declare_parameter<bool>("start_enabled", config_.start_enabled);

    config_.enable_singularity_protection =
        declare_parameter<bool>("enable_singularity_protection", config_.enable_singularity_protection);
    config_.singularity_slow_threshold =
        declare_parameter<double>("singularity_slow_threshold", config_.singularity_slow_threshold);
    config_.singularity_stop_threshold =
        declare_parameter<double>("singularity_stop_threshold", config_.singularity_stop_threshold);

    config_.move_to_initial_on_start =
        declare_parameter<bool>("move_to_initial_on_start", config_.move_to_initial_on_start);
    config_.initial_move_speed =
        declare_parameter<double>("initial_move_speed", config_.initial_move_speed);
    config_.initial_move_acceleration =
        declare_parameter<double>("initial_move_acceleration", config_.initial_move_acceleration);
    config_.initial_move_tolerance =
        declare_parameter<double>("initial_move_tolerance", config_.initial_move_tolerance);
    config_.init_joints = vectorToJointArray(
        declare_parameter<std::vector<double>>(
            "init_joints", {3.15, 0.0, 0.0, -1.571, -4.722, 1.573}),
        "init_joints");
    config_.initial_move_timeout_sec =
        declare_parameter<double>("initial_move_timeout_sec", config_.initial_move_timeout_sec);

    config_.warmup_allowed = declare_parameter<bool>("warmup_allowed", config_.warmup_allowed);
    config_.warmup_initial_joints = vectorToJointArray(
        declare_parameter<std::vector<double>>(
            "warmup_initial_joints", {-1.571, -0.69, -1.396, 4.48, -3.49, -2.1}),
        "warmup_initial_joints");
    config_.warmup_range_deg = declare_parameter<double>("warmup_range_deg", config_.warmup_range_deg);
    config_.warmup_duration_sec = declare_parameter<double>("warmup_duration_sec", config_.warmup_duration_sec);
    config_.warmup_movej_speed = declare_parameter<double>("warmup_movej_speed", config_.warmup_movej_speed);
    config_.warmup_movej_acceleration =
        declare_parameter<double>("warmup_movej_acceleration", config_.warmup_movej_acceleration);
    config_.warmup_tolerance_rad = declare_parameter<double>("warmup_tolerance_rad", config_.warmup_tolerance_rad);
    config_.warmup_random_seed = declare_parameter<int>("warmup_random_seed", config_.warmup_random_seed);
    config_.warmup_initial_timeout_sec =
        declare_parameter<double>("warmup_initial_timeout_sec", config_.warmup_initial_timeout_sec);
    config_.warmup_random_leg_timeout_sec =
        declare_parameter<double>("warmup_random_leg_timeout_sec", config_.warmup_random_leg_timeout_sec);
    config_.warmup_return_timeout_sec =
        declare_parameter<double>("warmup_return_timeout_sec", config_.warmup_return_timeout_sec);

    config_.settle_sec = declare_parameter<double>("warmup_settle_sec", config_.settle_sec);
    config_.stationary_velocity_rad_s =
        declare_parameter<double>("warmup_stationary_velocity_rad_s", config_.stationary_velocity_rad_s);
  }

  void validateParameters() const {
    auto requirePositive = [](double value, const char* name) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string("Parameter must be finite and positive: ") + name);
      }
    };

    requirePositive(config_.rtde_frequency_hz, "rtde_frequency_hz");
    requirePositive(config_.command_timeout_sec, "command_timeout_sec");
    requirePositive(config_.speedj_acceleration, "speedj_acceleration");
    requirePositive(config_.filter_arm_timeout_sec, "filter_arm_timeout_sec");
    requirePositive(config_.initial_move_speed, "initial_move_speed");
    requirePositive(config_.initial_move_acceleration, "initial_move_acceleration");
    requirePositive(config_.initial_move_tolerance, "initial_move_tolerance");
    requirePositive(config_.initial_move_timeout_sec, "initial_move_timeout_sec");
    requirePositive(config_.warmup_movej_speed, "warmup_movej_speed");
    requirePositive(config_.warmup_movej_acceleration, "warmup_movej_acceleration");
    requirePositive(config_.warmup_tolerance_rad, "warmup_tolerance_rad");
    requirePositive(config_.warmup_duration_sec, "warmup_duration_sec");
    requirePositive(config_.warmup_initial_timeout_sec, "warmup_initial_timeout_sec");
    requirePositive(config_.warmup_random_leg_timeout_sec, "warmup_random_leg_timeout_sec");
    requirePositive(config_.warmup_return_timeout_sec, "warmup_return_timeout_sec");
    requirePositive(config_.settle_sec, "warmup_settle_sec");
    requirePositive(config_.stationary_velocity_rad_s, "warmup_stationary_velocity_rad_s");

    const bool joints_valid =
        areAllFinite(config_.init_joints) &&
        areAllFinite(config_.warmup_initial_joints) &&
        areAllFinite(config_.maximum_joint_velocity) &&
        std::all_of(config_.maximum_joint_velocity.begin(),
                    config_.maximum_joint_velocity.end(),
                    [](double v) { return v > 0.0; });
    if (!joints_valid) {
      throw std::invalid_argument("Joint arrays must be finite and velocity limits must be positive");
    }

    if (!std::isfinite(config_.warmup_range_deg) ||
        config_.warmup_range_deg <= 0.0 ||
        config_.warmup_range_deg > 30.0 ||
        config_.warmup_duration_sec < 10.0 ||
        config_.warmup_duration_sec > 90.0) {
      throw std::invalid_argument("warmup_range_deg must be in (0, 30] and warmup_duration_sec in [10, 90]");
    }

    if (config_.enable_singularity_protection &&
        !(config_.singularity_slow_threshold > config_.singularity_stop_threshold &&
          config_.singularity_stop_threshold >= 0.0)) {
      throw std::invalid_argument("Singularity thresholds must satisfy slow > stop >= 0");
    }
  }

  void configureFilters() {
    for (auto& filter : force_filters_) {
      filter.configure(kForceFilterCutoffHz, config_.rtde_frequency_hz);
    }
  }

  void connectRtde() {
    control_ = std::make_unique<ur_rtde::RTDEControlInterface>(
        config_.robot_ip, config_.rtde_frequency_hz);
    receive_ = std::make_unique<ur_rtde::RTDEReceiveInterface>(
        config_.robot_ip, config_.rtde_frequency_hz);

    if (!control_->isConnected() || !receive_->isConnected()) {
      throw std::runtime_error("Failed to connect RTDE interfaces to " + config_.robot_ip);
    }
  }

  void setupRosInterfaces() {
    // Publishers
    joint_state_pub_ = create_publisher<sensor_msgs::msg::JointState>(
        "/q_robot", rclcpp::SensorDataQoS());
    ee_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/robot_ee_pose", 10);
    ee_twist_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>("/robot_ee_twist", 10);
    ft_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "/ur_ft", rclcpp::SensorDataQoS());
    manipulability_pub_ = create_publisher<std_msgs::msg::Float64>("/ur_manipulability", 10);
    enabled_pub_ = create_publisher<std_msgs::msg::Bool>("/ur_driver/enabled", 10);
    status_pub_ = create_publisher<std_msgs::msg::String>("/ur_driver/status", 10);
    motion_mode_pub_ = create_publisher<std_msgs::msg::String>("/ur_driver/motion_mode", 10);

    // Subscriptions
    qdot_cmd_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
        "/robot_qdot_cmd", 10,
        std::bind(&URDriverNode::onVelocityCommand, this, std::placeholders::_1));

    enable_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/ur_driver/enable", 10,
        [this](const std_msgs::msg::Bool::SharedPtr msg) {
          handleSetEnabled(msg->data);
        });

    filter_armed_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/learning_controller/armed", 10,
        std::bind(&URDriverNode::onFilterArmed, this, std::placeholders::_1));

    software_stop_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/ur_driver/software_stop", 10,
        [this](const std_msgs::msg::Bool::SharedPtr msg) {
          if (msg->data) {
            latchSoftwareStop("External software stop");
          }
        });

    // Services
    set_enabled_srv_ = create_service<std_srvs::srv::SetBool>(
        "/ur_driver/set_enabled",
        [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> req,
               std::shared_ptr<std_srvs::srv::SetBool::Response> res) {
          res->success = handleSetEnabled(req->data);
          res->message = res->success
                             ? (req->data ? "Driver enabled" : "Driver disable requested")
                             : "Enable rejected; see /ur_driver/status";
        });

    move_to_initial_srv_ = create_service<std_srvs::srv::Trigger>(
        "/ur_driver/move_to_initial",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          if (mode_ != MotionMode::Disabled || startup_move_pending_ || warmup_requested_ ||
              software_stop_ || velocity_enabled_ || !is_stationary_ ||
              !control_->isConnected() || !receive_->isConnected()) {
            res->success = false;
            res->message = "Initial move rejected: driver must be disabled, stationary, connected, and not stopped";
            return;
          }
          startup_move_pending_ = true;
          initial_abort_requested_ = false;
          res->success = true;
          res->message = "Move to init_joints requested";
          publishStatus("INITIAL_MOVE_REQUESTED_DISABLED");
        });

    start_warmup_srv_ = create_service<std_srvs::srv::Trigger>(
        "/ur_driver/start_ibvs_warmup",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          if (!config_.warmup_allowed || startup_move_pending_ || warmup_requested_ ||
              mode_ != MotionMode::Disabled || software_stop_ || velocity_enabled_ ||
              !control_->isConnected() || !receive_->isConnected() || !is_stationary_) {
            res->success = false;
            res->message = "Warm-up rejected: requires warmup_allowed, disabled mode, stationary state, and no stop";
            return;
          }
          // Only request a transition here; controlLoopTick() exclusively calls RTDEControlInterface.
          has_velocity_command_ = false;
          filter_armed_ = false;
          warmup_rng_.seed(static_cast<unsigned>(config_.warmup_random_seed));
          warmup_phase_ = WarmupPhase::ToInitial;
          warmup_requested_ = true;
          warmup_abort_requested_ = false;
          res->success = true;
          res->message = "Warm-up requested; control loop will start moveJ";
          publishStatus("IBVS_WARMUP_REQUESTED");
        });

    abort_warmup_srv_ = create_service<std_srvs::srv::Trigger>(
        "/ur_driver/abort_ibvs_warmup",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          res->success = warmup_requested_ ||
                         mode_ == MotionMode::Warmup ||
                         mode_ == MotionMode::WarmupStopping;
          if (res->success) {
            warmup_abort_requested_ = true;
          }
          res->message = res->success ? "Warm-up abort requested" : "No warm-up active";
        });

    reset_stop_srv_ = create_service<std_srvs::srv::Trigger>(
        "/ur_driver/reset_software_stop",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          if (mode_ != MotionMode::Disabled || !is_stationary_ ||
              warmup_requested_ || startup_move_pending_) {
            res->success = false;
            res->message = "Must be disabled and stationary to reset software stop";
            return;
          }
          software_stop_ = false;
          has_velocity_command_ = false;
          velocity_enabled_ = false;
          initial_abort_requested_ = false;
          warmup_abort_requested_ = false;
          res->success = true;
          res->message = "Software stop reset; driver remains disabled";
          publishStatus("SOFTWARE_STOP_RESET_DISABLED");
          RCLCPP_INFO(get_logger(), "Software stop cleared; motion mode remains DISABLED.");
        });
  }

  // ---------------------------------------------------------------------------
  // ROS Callbacks & Safety Gates
  // ---------------------------------------------------------------------------

  void onVelocityCommand(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
    // Ignore velocity commands while moveJ (initializing or warm-up) owns the robot.
    if (mode_ != MotionMode::Velocity && mode_ != MotionMode::Disabled) {
      return;
    }
    if (startup_move_pending_ || warmup_requested_) {
      return;
    }
    if (msg->data.size() != kNumJoints) {
      latchSoftwareStop("Invalid /robot_qdot_cmd length");
      return;
    }

    JointArray clamped{};
    for (size_t i = 0; i < kNumJoints; ++i) {
      if (!std::isfinite(msg->data[i])) {
        latchSoftwareStop("Non-finite value in /robot_qdot_cmd");
        return;
      }
      clamped[i] = std::clamp(
          msg->data[i],
          -config_.maximum_joint_velocity[i],
          config_.maximum_joint_velocity[i]);
    }

    latest_velocity_cmd_ = clamped;
    has_velocity_command_ = true;
    last_velocity_cmd_time_ = SteadyClock::now();
  }

  void onFilterArmed(const std_msgs::msg::Bool::SharedPtr msg) {
    if (!config_.synchronize_with_filter) {
      return;
    }
    filter_armed_ = msg->data;
    last_filter_armed_time_ = SteadyClock::now();

    // Disarming the filter only stops velocity streaming; it must NOT abort startup moveJ or warm-up.
    if (!filter_armed_) {
      requestVelocityDisable("FILTER_DISARMED");
    }
  }

  bool handleSetEnabled(bool enable) {
    if (!enable) {
      // Disabling speedJ must NOT abort an active startup moveJ or warm-up sequence.
      requestVelocityDisable("SERVICE_DISABLED");
      return true;
    }

    const bool can_enable =
        (mode_ == MotionMode::Disabled) &&
        !startup_move_pending_ &&
        !warmup_requested_ &&
        !software_stop_ &&
        is_stationary_ &&
        isFilterArmedAndFresh() &&
        (!config_.require_fresh_command_before_enable || isVelocityCommandFresh());

    if (!can_enable) {
      publishStatus("ENABLE_REJECTED");
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Enable rejected: mode=%s startup_pending=%d warmup_req=%d sw_stop=%d "
          "stationary=%d filter_ok=%d cmd_fresh=%d",
          motionModeToString(mode_),
          startup_move_pending_,
          warmup_requested_,
          software_stop_,
          is_stationary_,
          isFilterArmedAndFresh(),
          isVelocityCommandFresh());
      return false;
    }

    std::string readiness_error;
    if (!checkRobotReadyForMotion("velocity control", readiness_error)) {
      publishStatus("ENABLE_REJECTED");
      RCLCPP_WARN(get_logger(), "Enable rejected: %s", readiness_error.c_str());
      return false;
    }

    velocity_enabled_ = true;
    mode_ = MotionMode::Velocity;
    velocity_stream_active_ = false;
    velocity_stop_requested_ = false;
    publishStatus("SERVICE_ENABLED");
    RCLCPP_INFO(get_logger(), "Velocity streaming (speedJ) ENABLED.");
    return true;
  }

  void requestVelocityDisable(const std::string& reason) {
    velocity_enabled_ = false;
    has_velocity_command_ = false;
    if (mode_ == MotionMode::Velocity) {
      velocity_stop_requested_ = true;
      publishStatus(reason);
    }
  }

  void latchSoftwareStop(const std::string& reason) {
    if (!software_stop_) {
      RCLCPP_ERROR(get_logger(), "SOFTWARE STOP: %s", reason.c_str());
    }
    software_stop_ = true;
    velocity_enabled_ = false;
    has_velocity_command_ = false;
    startup_move_pending_ = false;
    warmup_requested_ = false;

    if (mode_ == MotionMode::Velocity) {
      velocity_stop_requested_ = true;
    } else if (mode_ == MotionMode::Initializing || mode_ == MotionMode::InitialStopping) {
      initial_abort_requested_ = true;
    } else if (mode_ == MotionMode::Warmup || mode_ == MotionMode::WarmupStopping) {
      warmup_abort_requested_ = true;
    }

    publishStatus("SOFTWARE_STOP_LATCHED: " + reason);
  }

  bool isVelocityCommandFresh() const {
    if (!has_velocity_command_) {
      return false;
    }
    const double age_sec =
        std::chrono::duration<double>(SteadyClock::now() - last_velocity_cmd_time_).count();
    return age_sec <= config_.command_timeout_sec;
  }

  bool isFilterArmedAndFresh() const {
    if (!config_.synchronize_with_filter) {
      return true;
    }
    if (!filter_armed_) {
      return false;
    }
    const double age_sec =
        std::chrono::duration<double>(SteadyClock::now() - last_filter_armed_time_).count();
    return age_sec <= config_.filter_arm_timeout_sec;
  }

  bool checkRobotReadyForMotion(const std::string& context, std::string& error_out) const {
    if (!control_->isConnected() || !receive_->isConnected()) {
      error_out = context + " failed: RTDE interface is not connected";
      return false;
    }

    const int32_t robot_mode = receive_->getRobotMode();
    if (robot_mode != kRobotModeRunning) {
      error_out = context + " failed: robot_mode=" + std::to_string(robot_mode) +
                  " (" + robotModeToString(robot_mode) + "), expected 7 (RUNNING - power on & release brakes)";
      return false;
    }

    const int32_t safety_mode = receive_->getSafetyMode();
    if (safety_mode != kSafetyModeNormal && safety_mode != kSafetyModeReduced) {
      error_out = context + " failed: safety_mode=" + std::to_string(safety_mode) +
                  " (" + safetyModeToString(safety_mode) + "), expected NORMAL or REDUCED";
      return false;
    }

    if (!control_->isProgramRunning()) {
      error_out = context +
                  " failed: RTDE control script is not running on the UR controller "
                  "(ensure Remote Control mode is enabled on the teach pendant)";
      return false;
    }

    return true;
  }

  // ---------------------------------------------------------------------------
  // Main 500 Hz Control Loop & Mode Handlers
  // ---------------------------------------------------------------------------

  void controlLoopTick() {
    try {
      if (!control_->isConnected() || !receive_->isConnected()) {
        throw std::runtime_error("RTDE disconnected");
      }

      const std::vector<double> q = receive_->getActualQ();
      const std::vector<double> qd = receive_->getActualQd();
      if (q.size() < kNumJoints || qd.size() < kNumJoints) {
        throw std::runtime_error("Invalid joint state vector size from RTDE");
      }

      is_stationary_ = std::all_of(
          qd.begin(), qd.begin() + kNumJoints,
          [this](double v) {
            return std::isfinite(v) && std::abs(v) < config_.stationary_velocity_rad_s;
          });

      publishRobotState(q, qd);

      switch (mode_) {
        case MotionMode::Disabled:
          handleDisabledMode(q);
          break;
        case MotionMode::Velocity:
          handleVelocityMode();
          break;
        case MotionMode::Initializing:
          handleInitializingMode(q, qd);
          break;
        case MotionMode::InitialStopping:
          handleInitialStoppingMode();
          break;
        case MotionMode::Warmup:
          handleWarmupMode(q, qd);
          break;
        case MotionMode::WarmupStopping:
          handleWarmupStoppingMode();
          break;
      }
    } catch (const std::exception& e) {
      const MotionMode previous_mode = mode_;
      latchSoftwareStop(std::string("RTDE cycle error: ") + e.what());
      try {
        if (previous_mode == MotionMode::Initializing ||
            previous_mode == MotionMode::InitialStopping) {
          stopInitialMove(true);
        } else if (previous_mode == MotionMode::Warmup ||
                   previous_mode == MotionMode::WarmupStopping) {
          stopWarmupMove(true);
        } else if (previous_mode == MotionMode::Velocity) {
          stopVelocityMode();
        }
      } catch (const std::exception& stop_err) {
        RCLCPP_ERROR(get_logger(), "Failed to stop motion after error: %s", stop_err.what());
      }
    }

    publishEnabledState();
    publishMotionMode();
  }

  void handleDisabledMode(const std::vector<double>& q) {
    // DISABLED sends no speedJ commands (not even continuous zeros).
    if (startup_move_pending_) {
      startup_move_pending_ = false;
      if (software_stop_) {
        RCLCPP_WARN(get_logger(), "Skipping startup initial move because software stop is latched.");
        return;
      }
      if (!is_stationary_) {
        latchSoftwareStop("Robot moving before startup positioning");
        return;
      }

      std::string readiness_error;
      if (!checkRobotReadyForMotion("Startup initial move", readiness_error)) {
        latchSoftwareStop(readiness_error);
        return;
      }

      mode_ = MotionMode::Initializing;
      initial_move_active_ = false;
      initial_abort_requested_ = false;
      has_velocity_command_ = false;
      filter_armed_ = false;

      RCLCPP_INFO(
          get_logger(),
          "Entering INITIALIZING: current_q=%s -> target_q=%s (max_err=%.4f rad)",
          formatJoints(q).c_str(),
          formatJoints(config_.init_joints).c_str(),
          maxJointDifference(q, config_.init_joints));
      publishStatus("INITIAL_MOVE_TO_CONFIG");
      return;
    }

    if (warmup_requested_) {
      if (warmup_abort_requested_) {
        warmup_requested_ = false;
        warmup_abort_requested_ = false;
        publishStatus("IBVS_WARMUP_ABORTED_DISABLED");
        return;
      }
      if (!is_stationary_) {
        latchSoftwareStop("Robot moving before warm-up");
        return;
      }

      std::string readiness_error;
      if (!checkRobotReadyForMotion("IBVS warm-up", readiness_error)) {
        latchSoftwareStop(readiness_error);
        return;
      }

      mode_ = MotionMode::Warmup;
      warmup_phase_ = WarmupPhase::ToInitial;
      warmup_move_active_ = false;
      warmup_return_pending_ = false;
      RCLCPP_INFO(get_logger(), "Entering WARMUP toward %s", formatJoints(config_.warmup_initial_joints).c_str());
      publishStatus("IBVS_WARMUP_TO_INITIAL");
    }
  }

  void handleVelocityMode() {
    if (velocity_stop_requested_ || software_stop_ || !velocity_enabled_ ||
        !isFilterArmedAndFresh() || !isVelocityCommandFresh()) {
      if (velocity_enabled_ && !isVelocityCommandFresh()) {
        latchSoftwareStop("Velocity command watchdog timeout");
      }
      stopVelocityMode();
      return;
    }

    double velocity_scale = 1.0;
    if (config_.enable_singularity_protection) {
      if (!std::isfinite(manipulability_) ||
          manipulability_ <= config_.singularity_stop_threshold) {
        latchSoftwareStop("Singularity stop threshold reached");
        stopVelocityMode();
        return;
      }
      if (manipulability_ < config_.singularity_slow_threshold) {
        velocity_scale = std::clamp(
            (manipulability_ - config_.singularity_stop_threshold) /
                (config_.singularity_slow_threshold - config_.singularity_stop_threshold),
            0.0, 1.0);
      }
    }

    JointArray scaled_cmd = latest_velocity_cmd_;
    for (double& v : scaled_cmd) {
      v *= velocity_scale;
    }

    const double dt = 1.0 / config_.rtde_frequency_hz;
    if (!control_->speedJ(jointArrayToVector(scaled_cmd), config_.speedj_acceleration, dt)) {
      throw std::runtime_error("RTDE speedJ command rejected");
    }
    velocity_stream_active_ = true;
  }

  void stopVelocityMode() {
    if (velocity_stream_active_) {
      control_->speedStop(config_.speedj_acceleration);
      velocity_stream_active_ = false;
    }
    mode_ = MotionMode::Disabled;
    velocity_enabled_ = false;
    velocity_stop_requested_ = false;
    if (!software_stop_) {
      publishStatus("VELOCITY_STOPPED_DISABLED");
    }
    RCLCPP_INFO(get_logger(), "Velocity streaming stopped; motion mode DISABLED.");
  }

  void handleInitializingMode(const std::vector<double>& q, const std::vector<double>& qd) {
    const auto now = SteadyClock::now();

    if (initial_abort_requested_ || software_stop_) {
      RCLCPP_WARN(get_logger(), "Aborting initial moveJ.");
      stopInitialMove(true);
      return;
    }

    if (!initial_move_active_) {
      if (!is_stationary_) {
        latchSoftwareStop("Robot moving before initial moveJ");
        return;
      }

      const double error = maxJointDifference(q, config_.init_joints);
      if (error < config_.initial_move_tolerance) {
        RCLCPP_INFO(
            get_logger(),
            "Robot is already at init_joints (max_err=%.4f rad < tol=%.4f rad).",
            error, config_.initial_move_tolerance);
        stopInitialMove(false);
        return;
      }

      std::string readiness_error;
      if (!checkRobotReadyForMotion("Initial moveJ", readiness_error)) {
        throw std::runtime_error(readiness_error);
      }

      const bool accepted = control_->moveJ(
          jointArrayToVector(config_.init_joints),
          config_.initial_move_speed,
          config_.initial_move_acceleration,
          /*asynchronous=*/true);
      if (!accepted) {
        throw std::runtime_error("RTDE moveJ rejected for initial configuration");
      }

      initial_move_active_ = true;
      initial_move_start_time_ = now;
      publishStatus("INITIAL_MOVE_RUNNING");
      RCLCPP_INFO(
          get_logger(),
          "Issued async moveJ to init_joints=%s (speed=%.2f, acc=%.2f).",
          formatJoints(config_.init_joints).c_str(),
          config_.initial_move_speed,
          config_.initial_move_acceleration);
      return;
    }

    if (!control_->isProgramRunning()) {
      throw std::runtime_error("UR RTDE control script stopped during initial moveJ");
    }

    const double error = maxJointDifference(q, config_.init_joints);
    const double max_vel = maxAbsVelocity(qd);
    const double elapsed = std::chrono::duration<double>(now - initial_move_start_time_).count();

    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Initial moveJ progress: elapsed=%.1fs max_err=%.4f rad max_vel=%.4f rad/s",
        elapsed, error, max_vel);

    if (error < config_.initial_move_tolerance &&
        max_vel < config_.stationary_velocity_rad_s &&
        elapsed > kMinMoveCheckElapsedSec) {
      RCLCPP_INFO(
          get_logger(),
          "Reached init_joints in %.2fs (max_err=%.4f rad); settling.",
          elapsed, error);
      stopInitialMove(false);
      return;
    }

    if (elapsed > config_.initial_move_timeout_sec) {
      throw std::runtime_error(
          "Initial moveJ timed out after " + std::to_string(elapsed) +
          "s (remaining max_err=" + std::to_string(error) + " rad)");
    }
  }

  void stopInitialMove(bool aborted) {
    // Only issue stopJ when interrupting an in-flight asynchronous moveJ.
    if (aborted && initial_move_active_ && control_ && control_->isConnected()) {
      control_->stopJ(config_.initial_move_acceleration);
    }
    initial_move_active_ = false;
    startup_move_pending_ = false;
    initial_abort_requested_ = false;
    mode_ = MotionMode::InitialStopping;
    initial_stopping_aborted_ = aborted;
    settle_start_time_ = SteadyClock::now();
    publishStatus("INITIAL_MOVE_STOPPING");
  }

  void handleInitialStoppingMode() {
    const double settled_for =
        std::chrono::duration<double>(SteadyClock::now() - settle_start_time_).count();
    if (!is_stationary_ || settled_for < config_.settle_sec) {
      return;
    }

    mode_ = MotionMode::Disabled;
    has_velocity_command_ = false;
    filter_armed_ = false;
    if (initial_stopping_aborted_) {
      RCLCPP_WARN(get_logger(), "Initial move ABORTED; motion mode DISABLED.");
      if (!software_stop_) {
        publishStatus("INITIAL_MOVE_ABORTED_DISABLED");
      }
    } else {
      RCLCPP_INFO(get_logger(), "Initial move COMPLETE; motion mode DISABLED.");
      publishStatus("INITIAL_MOVE_COMPLETE_DISABLED");
    }
  }

  void startWarmupLeg(const JointArray& goal) {
    std::string readiness_error;
    if (!checkRobotReadyForMotion("IBVS warm-up moveJ", readiness_error)) {
      throw std::runtime_error(readiness_error);
    }

    warmup_goal_ = goal;
    warmup_leg_start_time_ = SteadyClock::now();
    const bool accepted = control_->moveJ(
        jointArrayToVector(goal),
        config_.warmup_movej_speed,
        config_.warmup_movej_acceleration,
        /*asynchronous=*/true);
    if (!accepted) {
      throw std::runtime_error("RTDE warm-up moveJ rejected");
    }
    warmup_move_active_ = true;
  }

  void handleWarmupMode(const std::vector<double>& q, const std::vector<double>& qd) {
    const auto now = SteadyClock::now();

    if (warmup_abort_requested_ || software_stop_) {
      stopWarmupMove(true);
      return;
    }

    if (warmup_phase_ == WarmupPhase::Explore &&
        std::chrono::duration<double>(now - warmup_explore_start_time_).count() >=
            config_.warmup_duration_sec) {
      if (warmup_move_active_) {
        control_->stopJ(config_.warmup_movej_acceleration);
      }
      warmup_move_active_ = false;
      warmup_phase_ = WarmupPhase::Return;
      settle_start_time_ = now;
      warmup_return_pending_ = true;
      publishStatus("IBVS_WARMUP_RETURNING");
      return;
    }

    if (warmup_return_pending_) {
      const double settled_for =
          std::chrono::duration<double>(now - settle_start_time_).count();
      if (!is_stationary_ || settled_for < config_.settle_sec) {
        return;
      }
      warmup_return_pending_ = false;
    }

    if (!warmup_move_active_) {
      JointArray goal = config_.warmup_initial_joints;
      if (warmup_phase_ == WarmupPhase::Explore) {
        const double range_rad = config_.warmup_range_deg * kPi / 180.0;
        std::uniform_real_distribution<double> dist(-range_rad, range_rad);
        for (double& angle : goal) {
          angle += dist(warmup_rng_);
        }
      }
      startWarmupLeg(goal);
      return;
    }

    if (!control_->isProgramRunning()) {
      throw std::runtime_error("UR RTDE control script stopped during warm-up moveJ");
    }

    const double error = maxJointDifference(q, warmup_goal_);
    const double max_vel = maxAbsVelocity(qd);
    const double elapsed = std::chrono::duration<double>(now - warmup_leg_start_time_).count();

    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Warm-up phase=%d elapsed=%.1fs max_err=%.4f rad max_vel=%.4f rad/s",
        static_cast<int>(warmup_phase_), elapsed, error, max_vel);

    if (error < config_.warmup_tolerance_rad &&
        max_vel < config_.stationary_velocity_rad_s &&
        elapsed > kMinMoveCheckElapsedSec) {
      warmup_move_active_ = false;
      if (warmup_phase_ == WarmupPhase::ToInitial) {
        warmup_phase_ = WarmupPhase::Explore;
        warmup_explore_start_time_ = now;
        publishStatus("IBVS_WARMUP_EXPLORING");
      } else if (warmup_phase_ == WarmupPhase::Return) {
        stopWarmupMove(false);
      }
      return;
    }

    double timeout_sec = config_.warmup_random_leg_timeout_sec;
    if (warmup_phase_ == WarmupPhase::ToInitial) {
      timeout_sec = config_.warmup_initial_timeout_sec;
    } else if (warmup_phase_ == WarmupPhase::Return) {
      timeout_sec = config_.warmup_return_timeout_sec;
    }

    if (elapsed > timeout_sec) {
      throw std::runtime_error(
          "Warm-up moveJ timeout in phase=" + std::to_string(static_cast<int>(warmup_phase_)) +
          " (max_err=" + std::to_string(error) + " rad)");
    }
  }

  void stopWarmupMove(bool aborted) {
    if (aborted && warmup_move_active_ && control_ && control_->isConnected()) {
      control_->stopJ(config_.warmup_movej_acceleration);
    }
    warmup_move_active_ = false;
    warmup_requested_ = false;
    warmup_abort_requested_ = false;
    mode_ = MotionMode::WarmupStopping;
    warmup_stopping_aborted_ = aborted;
    settle_start_time_ = SteadyClock::now();
    publishStatus("IBVS_WARMUP_STOPPING");
  }

  void handleWarmupStoppingMode() {
    const double settled_for =
        std::chrono::duration<double>(SteadyClock::now() - settle_start_time_).count();
    if (!is_stationary_ || settled_for < config_.settle_sec) {
      return;
    }

    mode_ = MotionMode::Disabled;
    warmup_requested_ = false;
    has_velocity_command_ = false;
    if (warmup_stopping_aborted_) {
      RCLCPP_WARN(get_logger(), "IBVS warm-up ABORTED; motion mode DISABLED.");
      if (!software_stop_) {
        publishStatus("IBVS_WARMUP_ABORTED_DISABLED");
      }
    } else {
      RCLCPP_INFO(get_logger(), "IBVS warm-up COMPLETE; motion mode DISABLED.");
      publishStatus("IBVS_WARMUP_COMPLETE_DISABLED");
    }
  }

  // ---------------------------------------------------------------------------
  // State Publishing & Kinematics
  // ---------------------------------------------------------------------------

  double computeManipulability(const Eigen::MatrixXd& jacobian) const {
    if (jacobian.rows() != 6 || jacobian.cols() != 6 || !jacobian.allFinite()) {
      return 0.0;
    }
    const double det = (jacobian.transpose() * jacobian).determinant();
    return std::isfinite(det) ? std::sqrt(std::max(0.0, det)) : 0.0;
  }

  void publishRobotState(const std::vector<double>& q, const std::vector<double>& qd) {
    const rclcpp::Time stamp = now();

    // 1. JointState (/q_robot)
    sensor_msgs::msg::JointState joint_msg;
    joint_msg.header.stamp = stamp;
    joint_msg.header.frame_id = "base";
    joint_msg.name = {
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};
    joint_msg.position = q;
    joint_msg.velocity = qd;
    joint_state_pub_->publish(joint_msg);

    // 2. Forward kinematics & Jacobian
    Eigen::VectorXd q_eigen(kNumJoints);
    for (size_t i = 0; i < kNumJoints; ++i) {
      q_eigen(static_cast<Eigen::Index>(i)) = q[i];
    }
    kinematics_.cal_poseAll(q_eigen);
    const Eigen::VectorXd pose7 = convertPose6ToPose7(kinematics_.pose6);
    kinematics_.cal_jacobian(q_eigen);
    manipulability_ = computeManipulability(kinematics_.J);

    // 3. End-effector Pose (/robot_ee_pose)
    geometry_msgs::msg::PoseStamped pose_msg;
    pose_msg.header = joint_msg.header;
    pose_msg.pose.position.x = pose7(0);
    pose_msg.pose.position.y = pose7(1);
    pose_msg.pose.position.z = pose7(2);
    pose_msg.pose.orientation.w = pose7(3);
    pose_msg.pose.orientation.x = pose7(4);
    pose_msg.pose.orientation.y = pose7(5);
    pose_msg.pose.orientation.z = pose7(6);
    ee_pose_pub_->publish(pose_msg);

    // 4. End-effector Twist via finite differences (/robot_ee_twist)
    geometry_msgs::msg::TwistStamped twist_msg;
    twist_msg.header = joint_msg.header;
    if (has_previous_pose_) {
      const double dt = (stamp - previous_pose_time_).seconds();
      if (dt > 1e-5 && dt < 0.1) {
        const Eigen::Vector3d linear_vel = (pose7.head<3>() - previous_pose_.head<3>()) / dt;
        twist_msg.twist.linear.x = linear_vel.x();
        twist_msg.twist.linear.y = linear_vel.y();
        twist_msg.twist.linear.z = linear_vel.z();

        Eigen::Quaterniond prev_q(
            previous_pose_(3), previous_pose_(4), previous_pose_(5), previous_pose_(6));
        Eigen::Quaterniond curr_q(pose7(3), pose7(4), pose7(5), pose7(6));
        prev_q.normalize();
        curr_q.normalize();

        Eigen::Quaterniond delta_q = curr_q * prev_q.conjugate();
        if (delta_q.w() < 0.0) {
          delta_q.coeffs() *= -1.0;
        }
        const Eigen::AngleAxisd angle_axis(delta_q);
        const Eigen::Vector3d angular_vel = angle_axis.axis() * (angle_axis.angle() / dt);
        twist_msg.twist.angular.x = angular_vel.x();
        twist_msg.twist.angular.y = angular_vel.y();
        twist_msg.twist.angular.z = angular_vel.z();
      }
    }
    previous_pose_ = pose7;
    previous_pose_time_ = stamp;
    has_previous_pose_ = true;
    ee_twist_pub_->publish(twist_msg);

    // 5. Manipulability (/ur_manipulability)
    std_msgs::msg::Float64 manip_msg;
    manip_msg.data = manipulability_;
    manipulability_pub_->publish(manip_msg);

    // 6. Filtered TCP wrench (/ur_ft)
    const std::vector<double> tcp_force = receive_->getActualTCPForce();
    if (tcp_force.size() >= kNumJoints) {
      std_msgs::msg::Float64MultiArray ft_msg;
      ft_msg.data.resize(kNumJoints);
      for (size_t i = 0; i < kNumJoints; ++i) {
        ft_msg.data[i] = force_filters_[i].process(tcp_force[i]);
      }
      ft_pub_->publish(ft_msg);
    }
  }

  static const char* motionModeToString(MotionMode mode) {
    switch (mode) {
      case MotionMode::Disabled:        return "DISABLED";
      case MotionMode::Velocity:        return "VELOCITY";
      case MotionMode::Initializing:    return "INITIALIZING";
      case MotionMode::InitialStopping: return "INITIAL_STOPPING";
      case MotionMode::Warmup:          return "WARMUP";
      case MotionMode::WarmupStopping:  return "WARMUP_STOPPING";
    }
    return "UNKNOWN";
  }

  void publishStatus(const std::string& text) {
    std_msgs::msg::String msg;
    msg.data = text;
    status_pub_->publish(msg);
  }

  void publishEnabledState() {
    std_msgs::msg::Bool msg;
    msg.data = velocity_enabled_ && !software_stop_ && (mode_ == MotionMode::Velocity);
    enabled_pub_->publish(msg);
  }

  void publishMotionMode() {
    std_msgs::msg::String msg;
    msg.data = motionModeToString(mode_);
    motion_mode_pub_->publish(msg);
  }

  // ---------------------------------------------------------------------------
  // Member Data
  // ---------------------------------------------------------------------------

  Config config_{};

  // State machine
  MotionMode mode_{MotionMode::Disabled};
  WarmupPhase warmup_phase_{WarmupPhase::ToInitial};
  bool velocity_enabled_{false};
  bool software_stop_{false};
  bool is_stationary_{false};

  // Velocity control state
  bool filter_armed_{false};
  bool has_velocity_command_{false};
  bool velocity_stream_active_{false};
  bool velocity_stop_requested_{false};
  JointArray latest_velocity_cmd_{};
  SteadyClock::time_point last_velocity_cmd_time_{};
  SteadyClock::time_point last_filter_armed_time_{};

  // Initial moveJ state
  bool startup_move_pending_{false};
  bool initial_move_active_{false};
  bool initial_abort_requested_{false};
  bool initial_stopping_aborted_{false};
  SteadyClock::time_point initial_move_start_time_{};

  // Warm-up state
  bool warmup_requested_{false};
  bool warmup_abort_requested_{false};
  bool warmup_move_active_{false};
  bool warmup_return_pending_{false};
  bool warmup_stopping_aborted_{false};
  JointArray warmup_goal_{};
  std::mt19937 warmup_rng_{};
  SteadyClock::time_point warmup_explore_start_time_{};
  SteadyClock::time_point warmup_leg_start_time_{};
  SteadyClock::time_point settle_start_time_{};

  // RTDE & kinematics
  std::unique_ptr<ur_rtde::RTDEControlInterface> control_;
  std::unique_ptr<ur_rtde::RTDEReceiveInterface> receive_;
  URCustom kinematics_;
  std::array<ButterworthLowPass, kNumJoints> force_filters_{};
  double manipulability_{0.0};
  Eigen::VectorXd previous_pose_;
  rclcpp::Time previous_pose_time_{0, 0, RCL_ROS_TIME};
  bool has_previous_pose_{false};

  // ROS 2 interfaces
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr ee_pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr ee_twist_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ft_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr manipulability_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr enabled_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr motion_mode_pub_;

  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr qdot_cmd_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr filter_armed_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr software_stop_sub_;

  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr set_enabled_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr move_to_initial_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr start_warmup_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr abort_warmup_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_stop_srv_;

  rclcpp::TimerBase::SharedPtr control_timer_;
};

}  // namespace ur_pkg

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int exit_code = 0;

  try {
    rclcpp::spin(std::make_shared<ur_pkg::URDriverNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("ur_driver_node"), "Fatal error: %s", e.what());
    exit_code = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return exit_code;
}
```