"""Verify IBVS trajectory overlay speed and output images in a 2x2 video dashboard.

Mirrors ``act_pkg/act_pkg/test_img_process.py`` while reusing ``mpc_pkg.ibvs``
via ``act_pkg.trajectory_overlay``. Measures per-frame latency from image read
through complete overlay generation (excluding dashboard MP4 encoding/display).
Search ROI is used strictly for detection and is never overlaid.

# 1. Verify detections + descending parabolic trajectory (a > 0) + full timing CSV
python3 -m act_pkg.scripts.test_trajectory_overlay \
  --root /workspace/datasets/raw/episode_000102/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --ibvs-config /workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  --output /workspace/outputs/trajectory_overlay_with_det.mp4 \
  --save-frames-dir /workspace/outputs/overlay_frames_det \
  --timing-csv /workspace/outputs/overlay_timing.csv

# 2. Preview exact training-time look (sampled future points only, no boxes/labels)
python3 -m act_pkg.scripts.test_trajectory_overlay \
  --root /workspace/datasets/raw/episode_000102/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --ibvs-config /workspace/src/mpc_pkg/config/ibvs_blend.yaml \
  --output /workspace/outputs/trajectory_overlay_clean.mp4 \
  --no-draw-detections \
  --no-draw-labels \
  --forward-only \
  --point-spacing-px 20
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

from act_pkg.trajectory_overlay import (
    IBVSOverlayConfig,
    StereoTrajectoryOverlayProcessor,
    TrajectoryOverlayResult,
)

DEFAULT_IBVS_YAML = Path("/workspace/src/mpc_pkg/config/ibvs_blend.yaml")
VALID_IMAGE_METHODS = ("none", "dis", "bgs", "ibvs")


def read_config(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, Mapping) or "dataset" not in raw:
        raise ValueError(f"Expected top-level 'dataset' mapping in {path}")
    dataset = dict(raw["dataset"])
    cfg = dict(dataset.get("image_processing", {}) or {})
    method = str(cfg.get("method", "dis")).lower()
    if method not in VALID_IMAGE_METHODS:
        raise ValueError(f"image_processing.method must be one of {VALID_IMAGE_METHODS}")
    return dataset, cfg, method


def frames_in(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images: {folder}")
    return paths


def load_synchronized_frames(root: str | Path) -> tuple[list[Path], list[Path]]:
    root_path = Path(root)
    if not (root_path / "image1").is_dir() and (root_path / "images" / "image1").is_dir():
        root_path = root_path / "images"
    left = frames_in(root_path / "image1")
    right = frames_in(root_path / "image2")
    if len(left) != len(right):
        raise ValueError(f"Camera frame count mismatch: {len(left)} vs {len(right)}")
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError("Camera PNG basenames must match for synchronized comparison")
    return left, right


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read {path}")
    return image


def resize_bgr(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    h, w = image.shape[:2]
    target_w, target_h = size_wh
    if w == target_w and h == target_h:
        return image
    interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
    return cv2.resize(image, size_wh, interpolation=interp)


def panel(bgr: np.ndarray, title: str) -> np.ndarray:
    canvas = bgr.copy()
    bar_w = min(canvas.shape[1] - 1, max(360, len(title) * 11 + 16))
    cv2.rectangle(canvas, (0, 0), (bar_w, 32), (18, 18, 18), -1)
    cv2.putText(
        canvas,
        title,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_overlay_config(
    settings: Mapping[str, Any],
    config_path: str | Path,
    *,
    ibvs_config_path: str | Path | None,
    draw_detections: bool,
    draw_labels: bool,
    allow_full_frame: bool,
    require_descending: bool | None,
    require_positive_curvature: bool | None,
    min_downward_velocity_px_s: float | None,
    forward_only: bool | None,
    only_best_track: bool | None,
    num_points: int | None,
    point_spacing_px: float | None,
    max_extrapolation_px: float | None,
    render_style: str | None,
) -> IBVSOverlayConfig:
    """Layer ``ibvs_blend.yaml``, ``dataset.yaml``, and CLI overrides."""
    ibvs_section = dict(settings.get("ibvs", {}) or {})
    resolved_ibvs = ibvs_config_path
    if (
        resolved_ibvs is None
        and "ibvs_config" not in ibvs_section
        and "ibvs_config_path" not in ibvs_section
        and DEFAULT_IBVS_YAML.is_file()
    ):
        resolved_ibvs = DEFAULT_IBVS_YAML

    overlay_cfg = IBVSOverlayConfig.from_mapping(
        ibvs_section,
        ibvs_config_path=resolved_ibvs,
        base_dir=Path(config_path).resolve().parent,
    )
    overrides: dict[str, Any] = {
        "allow_full_frame": allow_full_frame or overlay_cfg.allow_full_frame,
        "draw_detections": draw_detections,
        "draw_labels": draw_labels,
    }
    optional_overrides = {
        "require_descending": require_descending,
        "require_positive_curvature": require_positive_curvature,
        "min_downward_velocity_px_s": min_downward_velocity_px_s,
        "forward_only": forward_only,
        "only_best_track": only_best_track,
        "num_overlay_points": num_points,
        "point_spacing_px": point_spacing_px,
        "max_extrapolation_px": max_extrapolation_px,
        "render_style": render_style,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value
    return overlay_cfg.apply_overrides(overrides)


def _camera_row_fields(prefix: str, res: TrajectoryOverlayResult) -> dict[str, Any]:
    return {
        f"{prefix}_detect_ms": res.timing.detect_ms,
        f"{prefix}_mot_ms": res.timing.mot_ms,
        f"{prefix}_predict_ms": res.timing.predict_ms,
        f"{prefix}_resize_ms": res.timing.resize_ms,
        f"{prefix}_draw_ms": res.timing.draw_ms,
        f"{prefix}_total_ms": res.timing.total_ms,
        f"{prefix}_tracks": len(res.tracks),
        f"{prefix}_curves": res.num_valid_trajectories,
        f"{prefix}_points": res.num_drawn_points,
    }


def _build_timing_row(
    frame_index: int,
    filename: str,
    stamp_ns: int,
    read_ms: float,
    proc_wall_ms: float,
    res1: TrajectoryOverlayResult,
    res2: TrajectoryOverlayResult,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "frame_index": frame_index,
        "filename": filename,
        "stamp_ns": stamp_ns,
        "read_ms": read_ms,
        "process_wall_ms": proc_wall_ms,
        "end_to_end_ms": read_ms + proc_wall_ms,
    }
    row.update(_camera_row_fields("cam1", res1))
    row.update(_camera_row_fields("cam2", res2))
    return row


def _build_dashboard(
    raw1: np.ndarray,
    raw2: np.ndarray,
    ov1: np.ndarray,
    ov2: np.ndarray,
    filename: str,
    out_wh: tuple[int, int],
    proc_wall_ms: float,
    e2e_ms: float,
    res1: TrajectoryOverlayResult,
    res2: TrajectoryOverlayResult,
) -> np.ndarray:
    orig1_panel = panel(
        resize_bgr(raw1, out_wh),
        f"Original image1 | {filename} | e2e {e2e_ms:.1f} ms ({1000.0 / max(e2e_ms, 1e-6):.1f} fps)",
    )
    orig2_panel = panel(
        resize_bgr(raw2, out_wh),
        f"Original image2 | proc {proc_wall_ms:.1f} ms",
    )
    ov1_panel = panel(
        ov1,
        f"IBVS image1 | trk={len(res1.tracks)} crv={res1.num_valid_trajectories} pts={res1.num_drawn_points}",
    )
    ov2_panel = panel(
        ov2,
        f"IBVS image2 | trk={len(res2.tracks)} crv={res2.num_valid_trajectories} pts={res2.num_drawn_points}",
    )
    return np.vstack(
        (np.hstack((orig1_panel, orig2_panel)), np.hstack((ov1_panel, ov2_panel)))
    )


def _write_timing_csv(csv_path: Path, rows: Sequence[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    print(f"Timing CSV saved: {csv_path}")


def _stats(values: Sequence[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(arr.mean()),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(arr.max()),
    )


def _print_latency_summary(
    rows: list[dict[str, Any]],
    target_fps: float,
    wall_elapsed: float,
    rejections: tuple[Counter[str], Counter[str]],
) -> None:
    if not rows:
        print("No frames processed.")
        return
    budget_ms = 1000.0 / max(target_fps, 1e-6)
    print(
        f"\n=== Latency Summary ({len(rows)} frames, "
        f"target {target_fps:.1f} Hz = {budget_ms:.2f} ms/frame) ==="
    )
    print(f"{'stage':<20} {'mean_ms':>9} {'p50_ms':>9} {'p95_ms':>9} {'max_ms':>9}")
    metrics = [
        ("read_ms", "read (2 PNGs)"),
        ("cam1_detect_ms", "cam1 detect"),
        ("cam1_mot_ms", "cam1 MOT"),
        ("cam1_predict_ms", "cam1 predict"),
        ("cam1_resize_ms", "cam1 resize"),
        ("cam1_draw_ms", "cam1 draw"),
        ("cam2_detect_ms", "cam2 detect"),
        ("cam2_mot_ms", "cam2 MOT"),
        ("cam2_predict_ms", "cam2 predict"),
        ("cam2_resize_ms", "cam2 resize"),
        ("cam2_draw_ms", "cam2 draw"),
        ("process_wall_ms", "process wall"),
        ("end_to_end_ms", "end-to-end (rd+proc)"),
    ]
    for key, label in metrics:
        mean_v, p50_v, p95_v, max_v = _stats([r[key] for r in rows])
        print(f"{label:<20} {mean_v:9.2f} {p50_v:9.2f} {p95_v:9.2f} {max_v:9.2f}")

    proc_mean = float(np.mean([r["process_wall_ms"] for r in rows]))
    e2e_mean = float(np.mean([r["end_to_end_ms"] for r in rows]))
    wall_fps = len(rows) / max(wall_elapsed, 1e-9)
    print(
        f"\nEffective throughput: "
        f"process_only={1000.0 / max(proc_mean, 1e-9):.2f} fps | "
        f"end_to_end={1000.0 / max(e2e_mean, 1e-9):.2f} fps | "
        f"dashboard_wall={wall_fps:.2f} fps"
    )
    print(
        f"Detections/curves: "
        f"cam1_tracks_frames={sum(r['cam1_tracks'] > 0 for r in rows)}/{len(rows)} "
        f"cam1_curve_frames={sum(r['cam1_curves'] > 0 for r in rows)}/{len(rows)} | "
        f"cam2_tracks_frames={sum(r['cam2_tracks'] > 0 for r in rows)}/{len(rows)} "
        f"cam2_curve_frames={sum(r['cam2_curves'] > 0 for r in rows)}/{len(rows)}"
    )
    print(
        f"Track rejections: "
        f"cam1={dict(rejections[0].most_common())} | "
        f"cam2={dict(rejections[1].most_common())}"
    )


def run(
    root: str | Path,
    config_path: str | Path,
    output: str | Path,
    *,
    ibvs_config_path: str | Path | None = None,
    draw_detections: bool = True,
    draw_labels: bool = True,
    parallel: bool = True,
    allow_full_frame: bool = False,
    require_descending: bool | None = None,
    require_positive_curvature: bool | None = None,
    min_downward_velocity_px_s: float | None = None,
    forward_only: bool | None = None,
    only_best_track: bool | None = None,
    num_points: int | None = None,
    point_spacing_px: float | None = None,
    max_extrapolation_px: float | None = None,
    render_style: str | None = None,
    fps_override: float | None = None,
    save_frames_dir: str | Path | None = None,
    timing_csv: str | Path | None = None,
    show: bool = False,
    max_frames: int | None = None,
) -> list[dict[str, Any]]:
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")

    dataset, settings, _ = read_config(config_path)
    height, width = map(int, dataset.get("image_size", [512, 512]))
    out_hw = (height, width)
    out_wh = (width, height)

    left, right = load_synchronized_frames(root)
    fps = float(fps_override if fps_override is not None else dataset.get("fps", 60))
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    frame_period_ns = max(1, int(round(1e9 / fps)))

    overlay_cfg = build_overlay_config(
        settings,
        config_path,
        ibvs_config_path=ibvs_config_path,
        draw_detections=draw_detections,
        draw_labels=draw_labels,
        allow_full_frame=allow_full_frame,
        require_descending=require_descending,
        require_positive_curvature=require_positive_curvature,
        min_downward_velocity_px_s=min_downward_velocity_px_s,
        forward_only=forward_only,
        only_best_track=only_best_track,
        num_points=num_points,
        point_spacing_px=point_spacing_px,
        max_extrapolation_px=max_extrapolation_px,
        render_style=render_style,
    )

    print(
        f"Config: ibvs_yaml={overlay_cfg.ibvs_config_path} | "
        f"templates={overlay_cfg.template_root} | "
        f"roi_csv={overlay_cfg.search_roi_file} (detect only) | "
        f"output_size={height}x{width} | mot={overlay_cfg.mot_enabled} | "
        f"pred={overlay_cfg.trajectory_prediction}(win={overlay_cfg.num_parabolic}) | "
        f"require_desc={overlay_cfg.require_descending}"
        f"(vy>{overlay_cfg.min_downward_velocity_px_s}) "
        f"pos_curv={overlay_cfg.require_positive_curvature} | "
        f"draw_det={draw_detections} draw_labels={draw_labels} | "
        f"parallel={parallel} forward_only={overlay_cfg.forward_only} "
        f"style={overlay_cfg.render_style}"
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 2, height * 2)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {output}")

    save_dir = Path(save_frames_dir) if save_frames_dir else None
    if save_dir is not None:
        (save_dir / "image1").mkdir(parents=True, exist_ok=True)
        (save_dir / "image2").mkdir(parents=True, exist_ok=True)

    count = min(len(left), max_frames) if max_frames is not None else len(left)
    rows: list[dict[str, Any]] = []
    rejections: tuple[Counter[str], Counter[str]] = (Counter(), Counter())
    wall_started = perf_counter()

    try:
        with StereoTrajectoryOverlayProcessor(overlay_cfg, parallel=parallel) as processor:
            for i in range(count):
                # Start strictly > 0 because FlightPredictor.add() ignores stamp <= 0.
                stamp_ns = (i + 1) * frame_period_ns

                t_read0 = perf_counter()
                raw1 = read_bgr(left[i])
                raw2 = read_bgr(right[i])
                t_read1 = perf_counter()

                (ov1, ov2), (res1, res2) = processor.process_pair_bgr(
                    raw1,
                    raw2,
                    stamp_ns,
                    output_size_hw=out_hw,
                    draw_detections=draw_detections,
                    draw_labels=draw_labels,
                )
                t_proc1 = perf_counter()

                read_ms = (t_read1 - t_read0) * 1000.0
                proc_wall_ms = (t_proc1 - t_read1) * 1000.0
                row = _build_timing_row(
                    i, left[i].name, stamp_ns, read_ms, proc_wall_ms, res1, res2
                )
                rows.append(row)

                for counter, res in zip(rejections, (res1, res2)):
                    for tr in res.tracks:
                        if tr.rejection_reason:
                            counter[tr.rejection_reason] += 1

                if save_dir is not None:
                    cv2.imwrite(str(save_dir / "image1" / left[i].name), ov1)
                    cv2.imwrite(str(save_dir / "image2" / right[i].name), ov2)

                # Dashboard rendering is outside the end-to-end latency timer above.
                dashboard = _build_dashboard(
                    raw1,
                    raw2,
                    ov1,
                    ov2,
                    left[i].name,
                    out_wh,
                    proc_wall_ms,
                    row["end_to_end_ms"],
                    res1,
                    res2,
                )
                writer.write(dashboard)
                if show:
                    cv2.imshow("IBVS trajectory overlay comparison", dashboard)
                    if cv2.waitKey(1) & 255 == 27:
                        break
    finally:
        writer.release()
        if show:
            cv2.destroyAllWindows()

    wall_elapsed = perf_counter() - wall_started

    if timing_csv is not None and rows:
        _write_timing_csv(Path(timing_csv), rows)

    _print_latency_summary(rows, fps, wall_elapsed, rejections)
    print(f"Dashboard video saved: {output}")
    if save_dir is not None:
        print(f"Overlaid PNG frames saved: {save_dir}")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="IBVS trajectory-overlay speed and visual comparison dashboard"
    )
    parser.add_argument(
        "--root",
        required=True,
        help="Episode or images folder containing image1/ and image2/",
    )
    parser.add_argument("--config", required=True, help="Path to act_pkg/config/dataset.yaml")
    parser.add_argument(
        "--ibvs-config",
        default=None,
        help="Optional path to mpc_pkg/config/ibvs_blend.yaml",
    )
    parser.add_argument(
        "--output",
        default="/workspace/outputs/trajectory_overlay_test.mp4",
        help="Output 2x2 comparison MP4 path",
    )
    parser.add_argument(
        "--draw-detections",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw detected/tracked ball bounding boxes and centers",
    )
    parser.add_argument(
        "--draw-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw track ID, ZNCC score, parabolic RMSE, and rejection reason labels",
    )
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Process cam1 and cam2 in parallel (2-worker thread pool)",
    )
    parser.add_argument(
        "--allow-full-frame",
        action="store_true",
        help="Allow full-frame matching if search_roi.csv has no entry for a camera",
    )
    parser.add_argument(
        "--require-descending",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require positive downward image velocity (vy > min_downward_velocity_px_s)",
    )
    parser.add_argument(
        "--require-positive-curvature",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require positive parabolic curvature (a > 0 in y = a*x^2 + b*x + c)",
    )
    parser.add_argument(
        "--min-downward-velocity-px-s",
        type=float,
        default=None,
        help="Minimum downward image velocity [px/s] when --require-descending is active",
    )
    parser.add_argument(
        "--forward-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sample predicted trajectory strictly forward from current ball position",
    )
    parser.add_argument(
        "--only-best-track",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overlay only the single lowest-RMSE track instead of all valid tracks",
    )
    parser.add_argument("--num-points", type=int, default=None, help="Sampled overlay points per track")
    parser.add_argument(
        "--point-spacing-px",
        type=float,
        default=None,
        help="Optional uniform pixel spacing along predicted arc (overrides fixed count density)",
    )
    parser.add_argument("--max-extrapolation-px", type=float, default=None)
    parser.add_argument("--render-style", choices=("points", "polyline", "both"), default=None)
    parser.add_argument("--fps", type=float, default=None, help="Override FPS used for timestamps and MP4")
    parser.add_argument("--save-frames-dir", default=None, help="Optional dir to save overlaid PNG frames")
    parser.add_argument("--timing-csv", default=None, help="Optional CSV path for per-frame timing breakdown")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    run(
        args.root,
        args.config,
        args.output,
        ibvs_config_path=args.ibvs_config,
        draw_detections=args.draw_detections,
        draw_labels=args.draw_labels,
        parallel=args.parallel,
        allow_full_frame=args.allow_full_frame,
        require_descending=args.require_descending,
        require_positive_curvature=args.require_positive_curvature,
        min_downward_velocity_px_s=args.min_downward_velocity_px_s,
        forward_only=args.forward_only,
        only_best_track=args.only_best_track,
        num_points=args.num_points,
        point_spacing_px=args.point_spacing_px,
        max_extrapolation_px=args.max_extrapolation_px,
        render_style=args.render_style,
        fps_override=args.fps,
        save_frames_dir=args.save_frames_dir,
        timing_csv=args.timing_csv,
        show=args.show,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()