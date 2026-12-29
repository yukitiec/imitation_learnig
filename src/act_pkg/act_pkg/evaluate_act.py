"""Memory-bounded two-protocol ACT evaluation across 24 recorded UR5e episodes.

Protocols:
  - ``teacher_forced`` : policy is reset before every observation frame.
  - ``chunked_replay`` : policy is reset every ``execution_steps`` frames.

Outputs generated in ``evaluation.output_directory``:
  - ``frame_metrics.csv``                : per-frame metric values (streamed to disk)
  - ``episode_metrics.csv``              : per-episode Q1/Q2/Q3/Q4/mean/RMSE summaries
  - ``latency.csv``                      : per-frame inference/queue latency
  - ``frame_distribution_summary.csv``   : pooled frame-level quartiles (holistic/C1-C3/12 subsettings)
  - ``episode_balanced_summary.csv``     : episode-mean quartiles (holistic/C1-C3/12 subsettings)
  - ``figures/boxplots/...``             : 3-condition & 12-subsetting boxplots
  - ``figures/reconstructions/...``      : per-episode joint angle & EE pose plots
  - ``manifest.json``                    : structured metadata for cross-model comparison
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import finite_difference, load_yaml, lowpass_zero_phase
from .evaluation_conditions import (
    ALL_SUBSETTINGS,
    CONDITION_ORDER,
    RAW_EPISODE_IDS,
    condition_for_episode,
    load_positions,
    subsetting_for_episode,
)
from .evaluation_metrics import compute_episode_metrics, hit_events, quantiles
from .evaluation_plots import (
    boxplot,
    plot_ee_pose_reconstruction,
    plot_joint_reconstruction,
)
from .evaluation_references import (
    ReferenceSettings,
    read_joint_sources,
    reference_kinematics,
)
from .optflow import VALID_IMAGE_METHODS
from .policy_adapter import extract_action_tensor, resolve_checkpoint

PROTOCOLS = ("teacher_forced", "chunked_replay")
WINDOWS = ("overall", "hitting_pm2s")
BOXPLOT_METRICS = (
    ("joint_angle_mae_rad", "rad"),
    ("ee_position_mm", "mm"),
    ("ee_orientation_deg", "degrees"),
)


class CSVStream:
    """Streaming CSV writer that flushes rows directly without buffering in RAM."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter | None = None
        self.count = 0

    def write(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self.count += 1

    def close(self) -> None:
        self._file.flush()
        self._file.close()


class ReservoirSampler:
    """Bounded-memory reservoir sampler for large frame-level distributions."""

    def __init__(self, limit: int, seed: int = 0) -> None:
        self.limit = max(1, int(limit))
        self._rng = np.random.default_rng(seed)
        self._samples: dict[Any, list[float]] = defaultdict(list)
        self._seen: dict[Any, int] = defaultdict(int)

    def add(self, key: Any, value: float) -> None:
        self._seen[key] += 1
        bucket = self._samples[key]
        if len(bucket) < self.limit:
            bucket.append(value)
        else:
            slot = int(self._rng.integers(0, self._seen[key]))
            if slot < self.limit:
                bucket[slot] = value

    def items(self) -> list[tuple[Any, list[float]]]:
        return sorted(self._samples.items())

    def get(self, key: Any) -> list[float]:
        return self._samples[key]

    @property
    def truncated_any(self) -> bool:
        return any(count > self.limit for count in self._seen.values())


def index_episodes(dataset: Any) -> dict[int, list[int]]:
    """Group dataset row indices by ``episode_index`` using metadata only (no video decode)."""
    table = getattr(dataset, "hf_dataset", None)
    if table is None or "episode_index" not in table.column_names:
        raise RuntimeError(
            "LeRobotDataset.hf_dataset episode_index metadata unavailable; "
            "refusing full dataset scan to protect memory."
        )
    episode_ids = np.asarray(table["episode_index"], dtype=np.int64)
    groups: dict[int, list[int]] = defaultdict(list)
    for row_idx, ep_id in enumerate(episode_ids):
        groups[int(ep_id)].append(row_idx)
    if len(groups) != len(RAW_EPISODE_IDS):
        raise ValueError(
            f"Expected {len(RAW_EPISODE_IDS)} validation episodes, found {len(groups)}"
        )
    return dict(groups)


def infer_single_step(
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    sample: dict[str, Any],
    required_keys: tuple[str, ...],
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Run one preprocessed -> policy -> postprocessed ACT inference step."""
    missing = [key for key in required_keys if key not in sample]
    if missing:
        raise KeyError(
            f"Dataset sample is missing features required by checkpoint: {missing}"
        )

    # Keep raw inputs on CPU when calling LeRobot preprocessor, then move tensors to device.
    observation = {
        key: sample[key].unsqueeze(0)
        for key in required_keys
        if torch.is_tensor(sample[key])
    }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    with torch.inference_mode():
        processed = preprocessor(observation)
        processed = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in processed.items()
        }
        raw_action = policy.select_action(processed)
        physical_action = extract_action_tensor(postprocessor(raw_action))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - started) * 1000.0

    vector = physical_action.detach().cpu().numpy().reshape(-1).astype(np.float64)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError(f"ACT returned invalid action: shape={vector.shape}")
    return vector, latency_ms


def validate_checkpoint_image_mode(policy_cfg: Any, requested_mode: str | None) -> str:
    """Infer or verify RGB ('none') vs. RGB+DIS ('dis') feature contract."""
    image_keys = set(policy_cfg.image_features)
    rgb_only = {"observation.images.left", "observation.images.right"}
    rgb_and_dis = rgb_only | {"observation.images.left_flow", "observation.images.right_flow"}

    if image_keys == rgb_only:
        inferred = "none"
    elif image_keys == rgb_and_dis:
        inferred = "dis"
    else:
        raise ValueError(f"Unexpected ACT image features: {sorted(image_keys)}")

    if requested_mode is not None:
        normalized = str(requested_mode).lower()
        if normalized not in VALID_IMAGE_METHODS:
            raise ValueError(f"image_processing_method must be one of {VALID_IMAGE_METHODS}")
        if normalized != inferred:
            raise ValueError(
                f"Configured image_processing_method={normalized!r} disagrees with "
                f"checkpoint features ({inferred!r}: {sorted(image_keys)})"
            )
    return inferred


def evaluate(config_path: str) -> None:
    cfg = load_yaml(config_path)
    eval_cfg = cfg["evaluation"]
    data_cfg = cfg["dataset"]

    dataset_root = Path(data_cfg["root"]).expanduser().resolve()
    raw_root = Path(data_cfg.get("raw_root", "/workspace/datasets/raw")).expanduser().resolve()
    positions_file = Path(eval_cfg["positions_csv"]).expanduser().resolve()
    hit_file = Path(
        eval_cfg.get("hit_csv", str(raw_root / "image_frame_index.csv"))
    ).expanduser().resolve()

    positions = load_positions(positions_file)
    hits = hit_events(hit_file)
    references = ReferenceSettings.from_mapping(eval_cfg.get("references"))

    backbone = str(eval_cfg.get("backbone", "act")).lower()
    formulation = str(eval_cfg.get("formulation", "baseline")).lower()
    execution_steps = int(eval_cfg.get("execution_steps", 8))
    hitting_window_sec = float(eval_cfg.get("hitting_window_sec", 2.0))
    generate_episode_plots = bool(eval_cfg.get("generate_episode_plots", True))
    action_limits = np.asarray(eval_cfg.get("action_abs_limits", [3.14] * 6), dtype=np.float64)

    if execution_steps < 1:
        raise ValueError("evaluation.execution_steps must be >= 1")
    if action_limits.shape != (6,) or np.any(action_limits <= 0.0):
        raise ValueError("evaluation.action_abs_limits must have 6 positive values")

    device = torch.device(eval_cfg.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")

    checkpoints = eval_cfg["checkpoints"]
    if len(checkpoints) != 1:
        raise ValueError("Offline evaluation expects exactly one checkpoint per run")

    output_dir = Path(
        eval_cfg.get("output_directory", "/workspace/outputs/act/evaluation_two_protocols")
    ).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not eval_cfg.get("overwrite", False):
        raise FileExistsError(f"Output directory {output_dir} exists; set evaluation.overwrite=true")
    output_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
    if int(info.get("total_episodes", -1)) != len(RAW_EPISODE_IDS):
        raise ValueError(f"Dataset must contain exactly {len(RAW_EPISODE_IDS)} episodes")

    # Prevent CPU oversubscription during single-frame video decoding.
    torch.set_num_threads(max(1, int(eval_cfg.get("torch_num_threads", 2))))
    torch.set_num_interop_threads(1)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print(f"[ACT EVAL] Opening LeRobot dataset at {dataset_root}", flush=True)
    dataset = LeRobotDataset(data_cfg["repo_id"], root=dataset_root)
    episode_index_map = index_episodes(dataset)

    checkpoint_dir = resolve_checkpoint(checkpoints[0])
    print(f"[ACT EVAL] Loading checkpoint: {checkpoint_dir}", flush=True)
    policy = ACTPolicy.from_pretrained(checkpoint_dir).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, checkpoint_dir)

    if getattr(policy.config, "temporal_ensemble_coeff", None) is not None:
        raise ValueError("Two-protocol evaluation requires temporal_ensemble_coeff=None")
    if not hasattr(policy, "reset") or not hasattr(policy, "select_action"):
        raise RuntimeError("ACTPolicy does not expose required reset()/select_action() API")

    n_action_steps = int(policy.config.n_action_steps)
    if execution_steps > n_action_steps:
        raise ValueError(
            f"execution_steps ({execution_steps}) exceeds policy.config.n_action_steps "
            f"({n_action_steps}); chunked_replay would trigger unintended mid-chunk replans."
        )

    image_mode = validate_checkpoint_image_mode(
        policy.config, eval_cfg.get("image_processing_method")
    )
    required_input_keys = tuple(policy.config.input_features.keys())
    print(
        f"[ACT EVAL] Ready (backbone={backbone}, formulation={formulation}, "
        f"image_mode={image_mode}, n_action_steps={n_action_steps})",
        flush=True,
    )

    plot_limit = max(1, int(eval_cfg.get("plot_samples_per_group", 10000)))
    frame_sampler = ReservoirSampler(limit=plot_limit, seed=0)
    episode_groups: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)

    with ExitStack() as stack:
        frame_csv = CSVStream(output_dir / "frame_metrics.csv")
        episode_csv = CSVStream(output_dir / "episode_metrics.csv")
        latency_csv = CSVStream(output_dir / "latency.csv")
        for stream in (frame_csv, episode_csv, latency_csv):
            stack.callback(stream.close)

        for raw_id, internal_id in zip(RAW_EPISODE_IDS, sorted(episode_index_map), strict=True):
            raw_ep_dir = raw_root / f"episode_{raw_id:06d}"
            times, frames, sources = read_joint_sources(raw_ep_dir)
            q_target = sources[references.joint_angle_reconstruction]
            ref_kin = reference_kinematics(
                sources,
                times,
                references,
                finite_difference,
                lowpass_zero_phase,
                eval_cfg.get("target_velocity_lowpass_hz"),
            )

            hit_time, hit_frame = hits[raw_id]
            frame_matches = np.where(frames == hit_frame)[0]
            if len(frame_matches) == 0 or abs(times[frame_matches[0]] - hit_time) > 0.1:
                raise ValueError(f"Episode {raw_id}: hit_time/hit_frame mismatch")

            dataset_indices = episode_index_map[internal_id]
            if len(dataset_indices) != len(times):
                raise ValueError(
                    f"Episode {raw_id}: LeRobot length ({len(dataset_indices)}) != "
                    f"raw CSV length ({len(times)})"
                )

            cond_label = condition_for_episode(raw_id)
            sub_label = subsetting_for_episode(raw_id, positions)
            masks = {
                "overall": np.ones(len(times), dtype=bool),
                "hitting_pm2s": np.abs(times - hit_time) <= hitting_window_sec,
            }

            for protocol in PROTOCOLS:
                policy.reset()
                pred_velocities = np.empty((len(dataset_indices), 6), dtype=np.float64)

                for local_i, dataset_i in enumerate(dataset_indices):
                    is_replan = (protocol == "teacher_forced") or (local_i % execution_steps == 0)
                    if is_replan:
                        policy.reset()

                    sample = dataset[dataset_i]
                    if (
                        "frame_index" in sample
                        and int(torch.as_tensor(sample["frame_index"]).item()) != int(frames[local_i])
                    ):
                        raise ValueError(
                            f"Episode {raw_id}: frame order mismatch at step {local_i}"
                        )

                    vel_vec, latency_ms = infer_single_step(
                        policy, preprocessor, postprocessor, sample, required_input_keys, device
                    )
                    pred_velocities[local_i] = vel_vec
                    latency_csv.write(
                        {
                            "protocol": protocol,
                            "episode": raw_id,
                            "frame": local_i,
                            "inference_or_queue_ms": latency_ms,
                            "replan": int(is_replan),
                        }
                    )
                    del sample

                pred_velocities = np.clip(pred_velocities, -action_limits, action_limits)

                summaries, series, trajectories = compute_episode_metrics(
                    times,
                    q_target,
                    pred_velocities,
                    hit_time,
                    ref_kin["action_velocity"],
                    hitting_window_sec=hitting_window_sec,
                    return_trajectories=True,
                )

                pred_accel = finite_difference(pred_velocities, times)
                series["joint_acceleration_mae_rad_s2"] = np.mean(
                    np.abs(pred_accel - ref_kin["acceleration"]), axis=1
                )
                series["gello_robot_tracking_mae_rad"] = np.mean(
                    np.abs(sources["q_gello"] - sources["q_robot"]), axis=1
                )
                for window_name, mask in masks.items():
                    for extra_metric in (
                        "joint_acceleration_mae_rad_s2",
                        "gello_robot_tracking_mae_rad",
                    ):
                        summaries[window_name][extra_metric] = quantiles(series[extra_metric][mask])

                # Write episode-level quartile summaries and accumulate episode-balanced groups.
                for window_name, metric_map in summaries.items():
                    for metric_name, stats in metric_map.items():
                        episode_csv.write(
                            {
                                "backbone": backbone,
                                "formulation": formulation,
                                "protocol": protocol,
                                "episode": raw_id,
                                "condition": cond_label,
                                "subsetting": sub_label,
                                "window": window_name,
                                "metric": metric_name,
                                **stats,
                            }
                        )
                        for group_name in ("holistic", cond_label, sub_label):
                            episode_groups[(protocol, window_name, metric_name, group_name)].append(
                                float(stats["mean"])
                            )

                # Stream frame-level metrics and update reservoir buckets for boxplots.
                for metric_name, values in series.items():
                    for i, raw_val in enumerate(values):
                        val = float(raw_val)
                        t_sec = float(times[i])
                        for window_name in WINDOWS:
                            if window_name == "hitting_pm2s" and not masks[window_name][i]:
                                continue
                            frame_csv.write(
                                {
                                    "protocol": protocol,
                                    "episode": raw_id,
                                    "condition": cond_label,
                                    "subsetting": sub_label,
                                    "window": window_name,
                                    "metric": metric_name,
                                    "time": t_sec,
                                    "value": val,
                                }
                            )
                            for group_name in ("holistic", cond_label, sub_label):
                                frame_sampler.add(
                                    (protocol, window_name, metric_name, group_name), val
                                )

                # Per-episode reconstruction plots (joint angles & EE pose).
                if generate_episode_plots:
                    recon_dir = output_dir / "figures" / "reconstructions" / protocol
                    ep_tag = f"ep_{raw_id:03d}_{sub_label}"
                    plot_joint_reconstruction(
                        times,
                        trajectories["q_gt"],
                        trajectories["q_pred"],
                        hit_time,
                        title=f"[{backbone}/{formulation} - {protocol}] Episode {raw_id} ({sub_label}) Joint Angles",
                        path=recon_dir / f"{ep_tag}_joints.png",
                        hitting_window_sec=hitting_window_sec,
                    )
                    plot_ee_pose_reconstruction(
                        times,
                        trajectories["pose_gt"],
                        trajectories["pose_pred"],
                        series["ee_position_mm"],
                        series["ee_orientation_deg"],
                        hit_time,
                        title=f"[{backbone}/{formulation} - {protocol}] Episode {raw_id} ({sub_label}) EE Pose",
                        path=recon_dir / f"{ep_tag}_ee_pose.png",
                        hitting_window_sec=hitting_window_sec,
                    )

                print(
                    f"[ACT EVAL] [{protocol}] episode={raw_id} ({sub_label}) done",
                    flush=True,
                )
                del pred_velocities, pred_accel, summaries, series, trajectories
                gc.collect()

            del times, frames, sources, q_target, ref_kin
            gc.collect()

        # Export pooled frame-distribution and episode-balanced summary CSVs.
        for filename, grouped_data in (
            ("frame_distribution_summary.csv", frame_sampler.items()),
            ("episode_balanced_summary.csv", sorted(episode_groups.items())),
        ):
            summary_csv = CSVStream(output_dir / filename)
            try:
                for (protocol, window_name, metric_name, group_name), values in grouped_data:
                    summary_csv.write(
                        {
                            "backbone": backbone,
                            "formulation": formulation,
                            "protocol": protocol,
                            "window": window_name,
                            "metric": metric_name,
                            "group": group_name,
                            **quantiles(np.asarray(values, dtype=np.float64)),
                        }
                    )
            finally:
                summary_csv.close()

        # Render 3-condition and 12-subsetting boxplots for all primary metrics.
        boxplot_dir = output_dir / "figures" / "boxplots"
        for protocol in PROTOCOLS:
            for window_name in WINDOWS:
                for metric_name, unit in BOXPLOT_METRICS:
                    cond_data = {
                        cond: frame_sampler.get((protocol, window_name, metric_name, cond))
                        for cond in CONDITION_ORDER
                    }
                    boxplot(
                        cond_data,
                        title=f"{backbone}/{formulation} ({protocol}): {window_name} {metric_name}",
                        ylabel=unit,
                        path=boxplot_dir / f"{protocol}_{window_name}_{metric_name}_3_conditions.png",
                    )

                    sub_data = {
                        sub: frame_sampler.get((protocol, window_name, metric_name, sub))
                        for sub in ALL_SUBSETTINGS
                    }
                    boxplot(
                        sub_data,
                        title=f"{backbone}/{formulation} ({protocol}): {window_name} {metric_name} (12 subsettings)",
                        ylabel=unit,
                        path=boxplot_dir / f"{protocol}_{window_name}_{metric_name}_12_subsettings.png",
                    )

    manifest = {
        "backbone": backbone,
        "formulation": formulation,
        "image_processing_method": image_mode,
        "checkpoint": str(checkpoint_dir),
        "protocols": list(PROTOCOLS),
        "windows": list(WINDOWS),
        "execution_steps": execution_steps,
        "n_action_steps": n_action_steps,
        "episodes": list(RAW_EPISODE_IDS),
        "references": references.__dict__,
        "position_map": str(positions_file),
        "hit_csv": str(hit_file),
        "hitting_window_sec": hitting_window_sec,
        "plot_samples_per_group": plot_limit,
        "reservoir_sampling_applied": frame_sampler.truncated_any,
        "note": "Offline recorded-observation evaluation; no closed-loop robot feedback.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[ACT EVAL] Complete: {output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="act_runner evaluate")
    parser.add_argument("--config", required=True, help="Path to evaluation YAML config.")
    args = parser.parse_args(argv)
    evaluate(args.config)


if __name__ == "__main__":
    main()