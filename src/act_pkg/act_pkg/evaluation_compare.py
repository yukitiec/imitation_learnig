"""Cross-formulation and inter-model comparison boxplots across evaluation runs.

Consumes ``manifest.json`` + ``episode_metrics.csv`` (or ``frame_metrics.csv``) produced
by ``act_pkg``, ``touch_pkg``, ``diffusion_pkg``, and ``flow_pkg`` to generate:
  - Plot 3: Model-formulation comparison within one backbone
            (baseline vs. wrench_conditioned vs. wrench_dreaming)
  - Plot 4: Inter-model comparison across backbones for the same formulation
  - Plot 5: Inter-model comparison using the best formulation within each backbone
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .evaluation_conditions import CONDITION_ORDER
from .evaluation_metrics import quantiles
from .evaluation_plots import boxplot, grouped_boxplot

DEFAULT_METRICS = (
    ("joint_angle_mae_rad", "rad"),
    ("ee_position_mm", "mm"),
    ("ee_orientation_deg", "degrees"),
)


def _load_run(
    eval_dir: Path,
    *,
    protocol: str,
    level: str,
    max_frame_samples: int = 20000,
) -> tuple[dict[str, Any], dict[tuple[str, str, str], list[float]]]:
    """Load manifest and metric values keyed by ``(window, metric, group)``."""
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)

    if level == "episode":
        csv_path = eval_dir / "episode_metrics.csv"
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["protocol"] != protocol:
                    continue
                val = float(row["mean"])
                window, metric, cond = row["window"], row["metric"], row["condition"]
                values[(window, metric, "holistic")].append(val)
                values[(window, metric, cond)].append(val)
    elif level == "frame":
        rng = np.random.default_rng(0)
        seen: dict[tuple[str, str, str], int] = defaultdict(int)
        csv_path = eval_dir / "frame_metrics.csv"
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["protocol"] != protocol:
                    continue
                val = float(row["value"])
                window, metric, cond = row["window"], row["metric"], row["condition"]
                for group in ("holistic", cond):
                    key = (window, metric, group)
                    seen[key] += 1
                    bucket = values[key]
                    if len(bucket) < max_frame_samples:
                        bucket.append(val)
                    else:
                        idx = int(rng.integers(0, seen[key]))
                        if idx < max_frame_samples:
                            bucket[idx] = val
    else:
        raise ValueError(f"level must be 'episode' or 'frame', got {level!r}")

    return manifest, dict(values)


def compare_evaluations(
    eval_dirs: list[Path],
    output_dir: Path,
    *,
    protocol: str = "chunked_replay",
    level: str = "frame",
    selection_metric: str = "ee_position_mm",
    selection_window: str = "hitting_pm2s",
) -> None:
    """Generate formulation-level, same-formulation inter-model, and best-per-backbone plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runs: list[tuple[str, str, dict[tuple[str, str, str], list[float]]]] = []

    for eval_dir in eval_dirs:
        manifest, data = _load_run(eval_dir, protocol=protocol, level=level)
        backbone = str(manifest.get("backbone", eval_dir.parent.name))
        formulation = str(manifest.get("formulation", eval_dir.name))
        runs.append((backbone, formulation, data))

    by_backbone: dict[str, dict[str, dict[tuple[str, str, str], list[float]]]] = defaultdict(dict)
    by_formulation: dict[str, dict[str, dict[tuple[str, str, str], list[float]]]] = defaultdict(dict)
    for backbone, formulation, data in runs:
        by_backbone[backbone][formulation] = data
        by_formulation[formulation][backbone] = data

    all_groups = ("holistic",) + CONDITION_ORDER
    summary_rows: list[dict[str, Any]] = []

    # 3. Model-formulation comparison within each backbone.
    for backbone, form_map in sorted(by_backbone.items()):
        if len(form_map) < 2:
            continue
        for window in ("overall", "hitting_pm2s"):
            for metric, unit in DEFAULT_METRICS:
                grouped = {
                    form: {grp: form_map[form].get((window, metric, grp), []) for grp in all_groups}
                    for form in sorted(form_map)
                }
                grouped_boxplot(
                    grouped,
                    title=f"Formulation Comparison ({backbone}, {protocol}): {window} {metric}",
                    ylabel=unit,
                    path=output_dir / "formulation_comparison" / f"{backbone}_{protocol}_{window}_{metric}.png",
                )

    # 4. Inter-model comparison across backbones with the same formulation.
    for formulation, backbone_map in sorted(by_formulation.items()):
        if len(backbone_map) < 2:
            continue
        for window in ("overall", "hitting_pm2s"):
            for metric, unit in DEFAULT_METRICS:
                grouped = {
                    bb: {grp: backbone_map[bb].get((window, metric, grp), []) for grp in all_groups}
                    for bb in sorted(backbone_map)
                }
                grouped_boxplot(
                    grouped,
                    title=f"Backbone Comparison ({formulation}, {protocol}): {window} {metric}",
                    ylabel=unit,
                    path=output_dir / "inter_model_same_formulation" / f"{formulation}_{protocol}_{window}_{metric}.png",
                )

    # 5. Inter-model comparison using the best formulation within each backbone.
    best_per_backbone: dict[str, tuple[str, dict[tuple[str, str, str], list[float]]]] = {}
    for backbone, form_map in sorted(by_backbone.items()):
        best_form = min(
            form_map.keys(),
            key=lambda f: float(
                np.median(form_map[f][(selection_window, selection_metric, "holistic")])
            ),
        )
        best_per_backbone[backbone] = (best_form, form_map[best_form])

    if len(best_per_backbone) >= 2:
        for window in ("overall", "hitting_pm2s"):
            for metric, unit in DEFAULT_METRICS:
                holistic_map = {}
                grouped_map = {}
                for backbone, (best_form, data) in sorted(best_per_backbone.items()):
                    label = f"{backbone}\n({best_form})"
                    holistic_map[label] = data.get((window, metric, "holistic"), [])
                    grouped_map[label] = {
                        grp: data.get((window, metric, grp), []) for grp in all_groups
                    }
                    if holistic_map[label]:
                        summary_rows.append(
                            {
                                "comparison": "best_per_backbone",
                                "backbone": backbone,
                                "formulation": best_form,
                                "protocol": protocol,
                                "window": window,
                                "metric": metric,
                                **quantiles(np.asarray(holistic_map[label], dtype=np.float64)),
                            }
                        )

                boxplot(
                    holistic_map,
                    title=f"Best Formulation per Backbone ({protocol}): {window} {metric} (Holistic)",
                    ylabel=unit,
                    path=output_dir / "inter_model_best" / f"best_{protocol}_{window}_{metric}_holistic.png",
                )
                grouped_boxplot(
                    grouped_map,
                    title=f"Best Formulation per Backbone ({protocol}): {window} {metric} by Condition",
                    ylabel=unit,
                    path=output_dir / "inter_model_best" / f"best_{protocol}_{window}_{metric}_by_condition.png",
                )

    if summary_rows:
        summary_path = output_dir / "comparison_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"[EVAL COMPARE] Comparison plots written to {output_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="act_runner compare")
    parser.add_argument(
        "--eval-dirs",
        nargs="+",
        required=True,
        help="List of completed evaluation output directories containing manifest.json.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to write comparison plots.")
    parser.add_argument("--protocol", default="chunked_replay", choices=("teacher_forced", "chunked_replay"))
    parser.add_argument("--level", default="frame", choices=("frame", "episode"))
    parser.add_argument("--selection-metric", default="ee_position_mm")
    parser.add_argument("--selection-window", default="hitting_pm2s")
    args = parser.parse_args(argv)

    compare_evaluations(
        [Path(p).expanduser().resolve() for p in args.eval_dirs],
        Path(args.output_dir).expanduser().resolve(),
        protocol=args.protocol,
        level=args.level,
        selection_metric=args.selection_metric,
        selection_window=args.selection_window,
    )


if __name__ == "__main__":
    main()