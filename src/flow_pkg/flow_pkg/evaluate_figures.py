"""Memory-bounded, two-protocol offline evaluation for Flow Matching policies.

Supports all three model formulations with identical evaluation contracts to
``act_pkg``, ``touch_pkg``, and ``diffusion_pkg``:
  1. ``baseline``          : 2 RGB (or 2 RGB + 2 DIS flow) + 6D joint state.
  2. ``force_conditioned`` : 2 RGB (or 2 RGB + 2 DIS flow) + 12D joint + F/T wrench.
  3. ``force_dreaming``    : same 12D input + auxiliary future wrench prediction head.

Normalization contract:
  - ``FlowDataset`` returns unnormalized physical ``state`` and ``future_ft`` plus
    ``[0, 1]`` float32 image tensors (matching training).
  - ``FlowPolicy.sample()`` applies ``MeanStdNormalizer`` internally once on input
    state and denormalizes predicted actions (and optional wrench) once back into
    physical units (``[rad/s]``, ``[N]``, ``[Nm]``).

Evaluation protocols (recorded observations, not closed-loop dynamics):
  - ``teacher_forced`` : replans at every frame ``i`` and applies action at ``offset``.
  - ``chunked_replay`` : replans every ``execution_steps`` frames and executes open-loop
    chunk actions ``offset .. offset + execution_steps - 1`` between replans.
"""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .evaluation_conditions import (
    CONDITIONS,
    EVALUATION_EPISODES,
    SUBSETTINGS,
    condition,
    hit_frames,
    read_mapping,
)
from .evaluation_metrics import fk_trajectories, stats
from .evaluation_plots import (
    boxplot,
    ee_pose_series_plot,
    joint_angle_series_plot,
    wrench_series_plot,
)
from .evaluation_references import (
    References,
    derivative,
    filtered_velocity,
    integrate,
    raw_trajectories,
)
from .evaluation_wrench import AXES, evaluate_wrench

PROTOCOLS: tuple[str, ...] = ("teacher_forced", "chunked_replay")
KINEMATIC_BOXPLOT_METRICS: tuple[tuple[str, str], ...] = (
    ("joint_angle_mae_rad", "Joint angle MAE [rad]"),
    ("ee_position_mm", "EE position error [mm]"),
    ("ee_orientation_deg", "EE orientation error [deg]"),
    ("action_velocity_mae_rad_s", "Action velocity MAE [rad/s]"),
    ("acceleration_mae_rad_s2", "Joint acceleration MAE [rad/s^2]"),
)
WRENCH_BOXPLOT_METRICS: tuple[tuple[str, str], ...] = (
    ("force_error_N", "Force L2 error [N]"),
    ("torque_error_Nm", "Torque L2 error [Nm]"),
)


class CsvWriter:
    """Streaming CSV writer that flushes rows without accumulating them in RAM."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None

    def append(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._stream, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)

    def close(self) -> None:
        self._stream.close()


def model_path(path: str | Path) -> Path:
    """Resolve a local ``FlowPolicy`` checkpoint directory containing ``model.pt``."""
    root = Path(path).expanduser().resolve()
    for candidate in (root, root / "pretrained_model"):
        if (candidate / "model.pt").is_file() and (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"No local FlowPolicy checkpoint (model.pt + config.json) found under {root}"
    )


def _infer_policy_mode(model_config: Any) -> str:
    if bool(model_config.force_dreaming):
        return "force_dreaming"
    return "force_conditioned" if int(model_config.state_dim) == 12 else "baseline"


def _validate_dataset_matches_model(cfg: dict[str, Any], model_config: Any) -> None:
    """Catch image-mode mismatches between evaluation YAML and saved checkpoint early."""
    processing = cfg.get("dataset", {}).get("image_processing", {})
    yaml_mode = (
        str(processing.get("method", "none")).lower()
        if processing.get("enabled", False)
        else "none"
    )
    ckpt_mode = str(model_config.image_processing_method).lower()
    if yaml_mode != ckpt_mode:
        raise ValueError(
            f"Image processing mismatch: evaluation YAML sets {yaml_mode!r}, "
            f"but checkpoint config expects {ckpt_mode!r}"
        )


def _index_validation_episodes(dataset: Any) -> dict[int, list[tuple[int, int]]]:
    """Index episode/frame positions from LeRobot metadata without decoding images."""
    base = getattr(dataset, "base", None)
    if base is None:
        base = getattr(dataset, "dataset", None)
    if base is None:
        raise RuntimeError("FlowDataset has no underlying LeRobotDataset (.base)")

    table = getattr(base, "hf_dataset", None)
    if table is None or not {"episode_index", "frame_index"}.issubset(
        set(table.column_names)
    ):
        raise RuntimeError(
            "Underlying LeRobot hf_dataset lacks 'episode_index'/'frame_index' columns"
        )
    if len(table) != len(dataset):
        raise ValueError(
            f"FlowDataset length ({len(dataset)}) differs from metadata ({len(table)})"
        )

    indices: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for dataset_idx, (ep_idx, frame_idx) in enumerate(
        zip(table["episode_index"], table["frame_index"])
    ):
        indices[int(ep_idx)].append((int(frame_idx), dataset_idx))
    return indices


def as_observation(
    sample: dict[str, Any],
    device: torch.device,
    image_mode: str,
) -> dict[str, Tensor]:
    """Convert one ``FlowDataset`` item into batched, finite float32 device tensors."""
    required_keys = ["state", "left", "right"]
    if image_mode == "dis":
        required_keys.extend(["left_flow", "right_flow"])

    missing = [key for key in required_keys if key not in sample]
    if missing:
        raise KeyError(f"Missing observation feature(s) in dataset sample: {missing}")

    obs: dict[str, Tensor] = {}
    for key in required_keys:
        tensor = torch.as_tensor(sample[key], dtype=torch.float32).unsqueeze(0).to(
            device, non_blocking=(device.type == "cuda")
        )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values detected in observation tensor {key!r}")
        obs[key] = tensor
    return obs


def sample_plan(
    model: Any,
    obs: dict[str, Tensor],
    seed: int,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run one deterministic Euler ODE rollout from seeded Gaussian noise."""
    device = obs["state"].device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(
        (1, int(model.config.horizon), int(model.config.action_dim)),
        device=device,
        dtype=obs["state"].dtype,
        generator=generator,
    )
    return model.sample(
        obs["state"],
        obs["left"],
        obs["right"],
        noise=noise,
        left_flow=obs.get("left_flow"),
        right_flow=obs.get("right_flow"),
        return_force=bool(model.config.force_dreaming),
    )


def _sample_seed_averaged_plan(
    *,
    model: Any,
    obs: dict[str, Tensor],
    seeds: list[int],
    raw_id: int,
    protocol: str,
    frame_idx: int,
    device: torch.device,
    latency_writer: CsvWriter,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Average denoised physical action (and optional wrench) chunks across noise seeds."""
    action_plans: list[np.ndarray] = []
    force_plans: list[np.ndarray] = []

    for seed in seeds:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()
        result = sample_plan(model, obs, seed + raw_id * 100003 + frame_idx)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        latency_writer.append(
            {
                "episode": raw_id,
                "protocol": protocol,
                "frame": frame_idx,
                "seed": seed,
                "latency_ms": latency_ms,
            }
        )

        action_tensor, force_tensor = (
            result if isinstance(result, tuple) else (result, None)
        )
        action_np = action_tensor[0].detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(action_np).all():
            raise ValueError(
                f"Non-finite predicted action chunk at episode={raw_id}, frame={frame_idx}"
            )
        action_plans.append(action_np)

        if force_tensor is not None:
            force_np = force_tensor[0].detach().cpu().numpy().astype(np.float64)
            if not np.isfinite(force_np).all():
                raise ValueError(
                    f"Non-finite predicted wrench chunk at episode={raw_id}, frame={frame_idx}"
                )
            force_plans.append(force_np)

    mean_action = np.mean(action_plans, axis=0)
    mean_force = np.mean(force_plans, axis=0) if force_plans else None
    return mean_action, mean_force


def _write_summary_csv(
    path: Path,
    grouped_values: dict[tuple[str, str, str, str], list[float]],
) -> None:
    writer = CsvWriter(path)
    try:
        for (protocol, window, metric, group), values in sorted(grouped_values.items()):
            writer.append(
                {
                    "protocol": protocol,
                    "window": window,
                    "metric": metric,
                    "group": group,
                    **stats(values),
                }
            )
    finally:
        writer.close()


def _write_kinematic_boxplots(
    distributions: dict[tuple[str, str, str, str], list[float]],
    figures_root: Path,
) -> None:
    """Save 3-condition and 12-subsetting boxplots for overall and hit +/- 2s windows."""
    for protocol in PROTOCOLS:
        for window in ("overall", "impact_pm2s"):
            for metric, unit in KINEMATIC_BOXPLOT_METRICS:
                cond_data = {
                    cond_name: distributions[(protocol, window, metric, cond_name)]
                    for cond_name in CONDITIONS
                }
                boxplot(
                    cond_data,
                    f"{protocol} | {window} | {metric} (3 conditions)",
                    unit,
                    figures_root / f"{protocol}_{window}_{metric}.png",
                )

                sub_data = {
                    sub_name: distributions[(protocol, window, metric, sub_name)]
                    for sub_name in SUBSETTINGS
                }
                boxplot(
                    sub_data,
                    f"{protocol} | {window} | {metric} (12 subsettings)",
                    unit,
                    figures_root / f"{protocol}_{window}_{metric}_12_subsettings.png",
                )


def _write_wrench_boxplots(
    force_groups: dict[tuple[str, str, str, str], list[float]],
    force_axis_abs: dict[tuple[str, str, str], list[float]],
    wrench_fig_root: Path,
) -> None:
    """Save condition/subsetting and per-axis wrench boxplots (N and Nm kept separate)."""
    for protocol in PROTOCOLS:
        for window in ("overall", "impact_pm0p5s"):
            # 3-condition and 12-subsetting boxplots for force [N] and torque [Nm] norms.
            for metric, unit in WRENCH_BOXPLOT_METRICS:
                if all(force_groups[(protocol, window, metric, c)] for c in CONDITIONS):
                    boxplot(
                        {c: force_groups[(protocol, window, metric, c)] for c in CONDITIONS},
                        f"{protocol} | {window} | {metric} (3 conditions)",
                        unit,
                        wrench_fig_root / f"{protocol}_{window}_{metric}.png",
                    )
                if all(force_groups[(protocol, window, metric, s)] for s in SUBSETTINGS):
                    boxplot(
                        {s: force_groups[(protocol, window, metric, s)] for s in SUBSETTINGS},
                        f"{protocol} | {window} | {metric} (12 subsettings)",
                        unit,
                        wrench_fig_root / f"{protocol}_{window}_{metric}_12_subsettings.png",
                    )

            # Grouped 3-axis force [N] and 3-axis torque [Nm] boxplots.
            force_axes = ("fx", "fy", "fz")
            if all(force_axis_abs[(protocol, window, axis)] for axis in force_axes):
                boxplot(
                    {axis: force_axis_abs[(protocol, window, axis)] for axis in force_axes},
                    f"{protocol} | {window} | Force axes absolute error",
                    "Absolute force error [N]",
                    wrench_fig_root / f"{protocol}_{window}_force_axes_boxplot.png",
                )

            torque_axes = ("tx", "ty", "tz")
            if all(force_axis_abs[(protocol, window, axis)] for axis in torque_axes):
                boxplot(
                    {axis: force_axis_abs[(protocol, window, axis)] for axis in torque_axes},
                    f"{protocol} | {window} | Torque axes absolute error",
                    "Absolute torque error [Nm]",
                    wrench_fig_root / f"{protocol}_{window}_torque_axes_boxplot.png",
                )

            # Individual axis boxplots preserved for backward compatibility.
            for axis in AXES:
                values = force_axis_abs[(protocol, window, axis)]
                if values:
                    unit = (
                        "Absolute error [N]"
                        if axis.startswith("f")
                        else "Absolute error [Nm]"
                    )
                    boxplot(
                        {axis: values},
                        f"{protocol}: {axis} ({window})",
                        unit,
                        wrench_fig_root / f"{protocol}_{window}_{axis}_boxplot.png",
                    )


def evaluate_with_figures(args: Any) -> dict[str, Any]:
    """Run full 24-episode Flow Matching evaluation and export CSVs, JSONs, and plots."""
    from .model import FlowPolicy
    from .runner import dataset_from_config, read_config

    cfg = read_config(args.config)
    ev = cfg["evaluation"]
    ds = cfg["dataset"]
    refs = References.from_dict(ev.get("references"))

    checkpoints = list(ev["checkpoints"])
    if len(checkpoints) != 1:
        raise ValueError(
            f"Exactly one checkpoint is required for evaluation, got {len(checkpoints)}"
        )

    device = torch.device(ev.get("device", "cuda"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for evaluation, but CUDA is unavailable")
        torch.backends.cudnn.benchmark = True

    torch.set_num_threads(max(1, int(ev.get("torch_num_threads", 2))))

    checkpoint_dir = model_path(checkpoints[0])
    model = FlowPolicy.load(checkpoint_dir, device).eval()
    _validate_dataset_matches_model(cfg, model.config)

    policy_mode = _infer_policy_mode(model.config)
    force_dreaming = bool(model.config.force_dreaming)

    execution_steps = int(ev.get("execution_steps", 8))
    offset = int(model.config.n_obs_steps) - 1
    horizon = int(model.config.horizon)
    if execution_steps < 1 or offset < 0 or offset + execution_steps > horizon:
        raise ValueError(
            f"Invalid chunk geometry: offset={offset}, execution_steps={execution_steps}, "
            f"horizon={horizon}"
        )
    if execution_steps > int(model.config.n_action_steps):
        print(
            f"[flow][WARN] execution_steps={execution_steps} exceeds checkpoint "
            f"n_action_steps={model.config.n_action_steps}; using valid horizon steps "
            f"[{offset}..{offset + execution_steps - 1}] / {horizon}",
            flush=True,
        )

    seeds = [int(seed) for seed in ev.get("noise_seeds", [0, 1, 2, 3, 4])]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("evaluation.noise_seeds must be non-empty and unique")

    if ds.get("episode_ranges") != [[101, 124]]:
        raise ValueError(
            f"Expected explicit held-out episode_ranges [[101, 124]], got {ds.get('episode_ranges')}"
        )

    dataset = dataset_from_config(cfg, model.config)
    episode_indices = _index_validation_episodes(dataset)
    if len(episode_indices) != len(EVALUATION_EPISODES):
        raise ValueError(
            f"Expected {len(EVALUATION_EPISODES)} validation episodes, "
            f"found {len(episode_indices)}"
        )

    position_map = read_mapping(ev["positions_csv"])
    hit_map = hit_frames(ev["hit_csv"])

    output_json = Path(ev["output"]).expanduser().resolve()
    root = output_json.parent
    overwrite = bool(ev.get("overwrite", False))
    if not overwrite:
        for guarded in (output_json, root / "frame_metrics.csv"):
            if guarded.exists():
                raise FileExistsError(
                    f"Output already exists (set overwrite: true to replace): {guarded}"
                )
    root.mkdir(parents=True, exist_ok=True)
    figures_root = root / "figures"

    writer_names = ["frame_metrics.csv", "episode_metrics.csv", "latency.csv"]
    if force_dreaming:
        writer_names.extend(["wrench_frame_metrics.csv", "wrench_impact_peaks.csv"])
    writers = {name: CsvWriter(root / name) for name in writer_names}

    distributions: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    episode_means: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    force_groups: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    force_axis_abs: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    wrench_reports: list[dict[str, Any]] = []
    episode_count = 0

    raw_root = Path(ds["raw_root"])
    vel_lpf_hz = ev.get("target_velocity_lowpass_hz", 5.0)
    image_mode = str(model.config.image_processing_method)

    try:
        with torch.inference_mode():
            for raw_id, internal_ep in zip(EVALUATION_EPISODES, sorted(episode_indices)):
                entries = sorted(episode_indices[internal_ep])
                frame_numbers = [frame_idx for frame_idx, _ in entries]
                if frame_numbers != list(range(len(entries))):
                    raise ValueError(f"Non-consecutive frame indices in episode {raw_id}")

                times, sources = raw_trajectories(raw_root, raw_id)
                if len(times) != len(entries):
                    raise ValueError(
                        f"Frame count mismatch for episode {raw_id}: "
                        f"raw={len(times)} vs dataset={len(entries)}"
                    )

                hit_frame = hit_map[raw_id]
                if hit_frame not in frame_numbers:
                    raise ValueError(
                        f"Hit frame {hit_frame} outside episode {raw_id} (len={len(entries)})"
                    )

                hit_time = float(times[hit_frame])
                cond_group = condition(raw_id)
                subsetting = f"{cond_group}_{position_map[raw_id]}"

                ref_vel = derivative(sources[refs.action_prediction], times)
                ref_accel_vel = filtered_velocity(
                    sources[refs.acceleration], times, vel_lpf_hz
                )
                ref_acc = derivative(ref_accel_vel, times)
                ref_joints = sources[refs.joint_angle_reconstruction]
                gello_robot_err = np.mean(
                    np.abs(sources["q_gello"] - sources["q_robot"]), axis=1
                )

                for protocol in PROTOCOLS:
                    pred_velocity = np.empty((len(times), 6), dtype=np.float64)
                    w_times: list[float] = []
                    w_pred: list[np.ndarray] = []
                    w_target: list[np.ndarray] = []

                    action_plan: np.ndarray | None = None
                    ft_plan: np.ndarray | None = None

                    for i, (_, dataset_index) in enumerate(entries):
                        replan = (protocol == "teacher_forced") or (i % execution_steps == 0)
                        if replan:
                            sample = dataset[dataset_index]
                            obs = as_observation(sample, device, image_mode)
                            action_plan, ft_plan = _sample_seed_averaged_plan(
                                model=model,
                                obs=obs,
                                seeds=seeds,
                                raw_id=raw_id,
                                protocol=protocol,
                                frame_idx=i,
                                device=device,
                                latency_writer=writers["latency.csv"],
                            )
                            del obs

                        assert action_plan is not None
                        chunk_step = (
                            offset
                            if protocol == "teacher_forced"
                            else offset + (i % execution_steps)
                        )
                        pred_velocity[i] = action_plan[chunk_step]

                        # Score t+1 wrench forecast strictly on fresh plans so all
                        # samples share the exact same lead time.
                        if force_dreaming and replan and (i + 1 < len(times)):
                            if ft_plan is None:
                                raise ValueError(
                                    "force_dreaming=True but model returned no wrench head"
                                )
                            valid_flag = sample.get("force_valid")
                            is_valid = (
                                True
                                if valid_flag is None
                                else bool(torch.as_tensor(valid_flag).reshape(-1)[0])
                            )
                            if is_valid:
                                target_wrench = (
                                    torch.as_tensor(sample["future_ft"])
                                    .cpu()
                                    .numpy()[0]
                                    .astype(np.float64)
                                )
                                pred_wrench = np.asarray(ft_plan[0], dtype=np.float64)
                                if (
                                    pred_wrench.shape != (6,)
                                    or target_wrench.shape != (6,)
                                    or not np.isfinite(pred_wrench).all()
                                    or not np.isfinite(target_wrench).all()
                                ):
                                    raise ValueError(
                                        f"Invalid wrench vector at episode={raw_id}, frame={i}"
                                    )

                                target_time = float(times[i + 1])
                                w_times.append(target_time)
                                w_pred.append(pred_wrench)
                                w_target.append(target_wrench)

                                err = pred_wrench - target_wrench
                                wrench_row = {
                                    "episode": raw_id,
                                    "protocol": protocol,
                                    "condition": cond_group,
                                    "subsetting": subsetting,
                                    "target_frame": i + 1,
                                    "time_s": target_time,
                                    "hit_time_s": hit_time,
                                    **{
                                        f"{axis}_error": float(err[k])
                                        for k, axis in enumerate(AXES)
                                    },
                                    "force_error_N": float(np.linalg.norm(err[:3])),
                                    "torque_error_Nm": float(np.linalg.norm(err[3:])),
                                }
                                writers["wrench_frame_metrics.csv"].append(wrench_row)

                                in_impact = abs(target_time - hit_time) <= 0.5
                                for window_name, inside in (
                                    ("overall", True),
                                    ("impact_pm0p5s", in_impact),
                                ):
                                    if not inside:
                                        continue
                                    for metric_key in ("force_error_N", "torque_error_Nm"):
                                        for grp in ("holistic", cond_group, subsetting):
                                            force_groups[
                                                (protocol, window_name, metric_key, grp)
                                            ].append(wrench_row[metric_key])
                                    for axis in AXES:
                                        force_axis_abs[
                                            (protocol, window_name, axis)
                                        ].append(abs(wrench_row[f"{axis}_error"]))

                        if replan:
                            del sample

                    # Integrate predicted velocities and compute single-pass UR5e FK.
                    reconstructed_q = integrate(ref_joints[0], pred_velocity, times)
                    fk_res = fk_trajectories(reconstructed_q, ref_joints)

                    measures: dict[str, np.ndarray] = {
                        "action_velocity_mae_rad_s": np.mean(
                            np.abs(pred_velocity - ref_vel), axis=1
                        ),
                        "joint_angle_mae_rad": np.mean(
                            np.abs(reconstructed_q - ref_joints), axis=1
                        ),
                        "ee_position_mm": fk_res.pos_error_mm,
                        "ee_orientation_deg": fk_res.ori_error_deg,
                        "acceleration_mae_rad_s2": np.mean(
                            np.abs(derivative(pred_velocity, times) - ref_acc), axis=1
                        ),
                        "gello_robot_tracking_mae_rad": gello_robot_err,
                    }

                    # Stream frame- and episode-level kinematic metrics for overall & +/-2s.
                    window_masks = (
                        ("overall", np.ones(len(times), dtype=bool)),
                        ("impact_pm2s", np.abs(times - hit_time) <= 2.0),
                    )
                    for window_name, mask in window_masks:
                        frame_idxs = np.flatnonzero(mask)
                        for metric_name, values in measures.items():
                            selected = values[mask]
                            writers["episode_metrics.csv"].append(
                                {
                                    "episode": raw_id,
                                    "protocol": protocol,
                                    "condition": cond_group,
                                    "subsetting": subsetting,
                                    "window": window_name,
                                    "metric": metric_name,
                                    **stats(selected),
                                }
                            )
                            for frame_idx in frame_idxs:
                                writers["frame_metrics.csv"].append(
                                    {
                                        "episode": raw_id,
                                        "protocol": protocol,
                                        "condition": cond_group,
                                        "subsetting": subsetting,
                                        "window": window_name,
                                        "metric": metric_name,
                                        "frame": int(frame_idx),
                                        "time_s": float(times[frame_idx]),
                                        "value": float(values[frame_idx]),
                                    }
                                )
                            for grp in ("holistic", cond_group, subsetting):
                                distributions[
                                    (protocol, window_name, metric_name, grp)
                                ].extend(selected.tolist())
                                episode_means[
                                    (protocol, window_name, metric_name, grp)
                                ].append(float(selected.mean()))

                    # Per-episode reconstruction plots: Joint Angles & EE Pose.
                    joint_angle_series_plot(
                        times,
                        reconstructed_q,
                        ref_joints,
                        hit_time,
                        figures_root
                        / "joint_angles"
                        / f"episode_{raw_id:06d}_{protocol}.png",
                        f"Episode {raw_id} ({subsetting}) | {protocol} | Joint Angle Reconstruction",
                    )
                    ee_pose_series_plot(
                        times,
                        fk_res.pred_pos_mm,
                        fk_res.truth_pos_mm,
                        fk_res.pred_rpy_deg,
                        fk_res.truth_rpy_deg,
                        hit_time,
                        figures_root
                        / "ee_pose"
                        / f"episode_{raw_id:06d}_{protocol}.png",
                        f"Episode {raw_id} ({subsetting}) | {protocol} | EE Pose Reconstruction (UR5e FK)",
                    )

                    # Force-dreaming wrench episode diagnostics & reconstruction plot.
                    if force_dreaming:
                        if not w_times:
                            raise ValueError(
                                f"No valid wrench forecasts for episode {raw_id} ({protocol})"
                            )
                        wt = np.asarray(w_times, dtype=np.float64)
                        wp = np.asarray(w_pred, dtype=np.float64)
                        wy = np.asarray(w_target, dtype=np.float64)

                        wrench_metrics = evaluate_wrench(wt, wp, wy, hit_time, window=0.5)
                        wrench_reports.append(
                            {
                                "episode": raw_id,
                                "protocol": protocol,
                                "condition": cond_group,
                                "subsetting": subsetting,
                                "metrics": wrench_metrics,
                            }
                        )

                        peaks = wrench_metrics.get("impact_peaks")
                        if peaks is not None:
                            for signal_name in ("force", "torque"):
                                p_info = peaks[signal_name]
                                writers["wrench_impact_peaks.csv"].append(
                                    {
                                        "episode": raw_id,
                                        "protocol": protocol,
                                        "condition": cond_group,
                                        "subsetting": subsetting,
                                        "signal": signal_name,
                                        **p_info,
                                    }
                                )

                        wrench_series_plot(
                            wt,
                            wp,
                            wy,
                            hit_time,
                            figures_root
                            / "wrench"
                            / f"episode_{raw_id:06d}_{protocol}.png",
                            f"Episode {raw_id} ({subsetting}) | {protocol} | t+1 Wrench Forecast",
                        )

                    print(f"[flow] episode={raw_id} ({subsetting}) {protocol} done", flush=True)
                episode_count += 1
    finally:
        for writer in writers.values():
            writer.close()

    # Write holistic, 3-condition, and 12-subsetting summary CSV tables.
    _write_summary_csv(root / "frame_distribution_summary.csv", distributions)
    _write_summary_csv(root / "episode_balanced_summary.csv", episode_means)
    _write_kinematic_boxplots(distributions, figures_root)

    if force_dreaming:
        (root / "wrench_episode_metrics.json").write_text(
            json.dumps(wrench_reports, indent=2) + "\n", encoding="utf-8"
        )
        _write_summary_csv(root / "wrench_group_summary.csv", force_groups)
        _write_wrench_boxplots(force_groups, force_axis_abs, figures_root / "wrench")

    report = {
        "backbone": "flow_matching",
        "policy_mode": policy_mode,
        "image_processing_method": image_mode,
        "episodes": episode_count,
        "protocols": list(PROTOCOLS),
        "references": vars(refs),
        "execution_steps": execution_steps,
        "checkpoint_n_action_steps": int(model.config.n_action_steps),
        "horizon": horizon,
        "n_obs_steps": int(model.config.n_obs_steps),
        "ode_steps": int(model.config.ode_steps),
        "noise_seeds": seeds,
        "checkpoint": str(checkpoint_dir),
        "force_dreaming": force_dreaming,
        "warning": (
            "Offline recorded-observation evaluation (not closed-loop dynamics); "
            "wrench t+1 is scored only on fresh planning steps."
        ),
    }
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report