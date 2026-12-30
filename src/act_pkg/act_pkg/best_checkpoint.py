"""Conservative, non-destructive LeRobot ACT checkpoint selection.

Selects a training-best checkpoint symlink (``checkpoints/best``) only when
saved weights can be matched to finite, step-aligned training losses within
``log_interval``. Otherwise all checkpoints are preserved untouched and a
diagnostic ``best_checkpoint.json`` report is written.
"""
from __future__ import annotations

import json
import math
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

# Recognized model weight filenames inside a LeRobot ``pretrained_model`` directory.
WEIGHTS: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
)

NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"

# Matches LeRobot console step formats such as:
#   step:1000, step=1000, step:25K, step:100K, step:1.5M
STEP = re.compile(
    r"\b(?:step|steps|update|updates)"
    r"\s*[:= ]\s*"
    r"(\d+(?:\.\d+)?)"
    r"([KkMm]?)\b",
    re.IGNORECASE,
)
LOSS = re.compile(r"\b(?:train[/_]loss|loss)\s*[:= ]\s*" + NUMBER, re.IGNORECASE)

_STEP_MULTIPLIERS: dict[str, Decimal] = {
    "": Decimal(1),
    "K": Decimal(1_000),
    "M": Decimal(1_000_000),
}
_VALIDATION_KEYWORDS: tuple[str, ...] = (
    "eval/loss",
    "validation_loss",
    "val/loss",
)
_CHECKPOINT_DIR_PATTERN = re.compile(
    r"(?:checkpoint[_-]|step[_-])?(\d+)",
    re.IGNORECASE,
)


def parse_step_number(match: re.Match[str]) -> int:
    """Convert a regex-matched step count (with optional K/M suffix) to an int.

    Uses ``Decimal`` arithmetic so values like ``0.57K`` convert exactly to
    ``570`` without binary floating-point rounding errors.
    """
    raw_number = match.group(1)
    suffix = match.group(2).upper()

    try:
        scaled = Decimal(raw_number) * _STEP_MULTIPLIERS[suffix]
    except (InvalidOperation, KeyError) as error:
        raise ValueError(f"Invalid training step: {match.group(0)}") from error

    if not scaled.is_finite():
        raise ValueError(f"Non-finite training step: {match.group(0)}")

    integral = scaled.to_integral_value()
    if scaled != integral:
        raise ValueError(f"Training step is not an integer: {match.group(0)}")

    return int(integral)


def parse_losses(log: Path) -> dict[int, float]:
    """Extract step-aligned finite training losses from a LeRobot console log.

    Supported formats include:
      * ``step:25K loss:0.250``
      * ``step:100K loss:0.182``
      * ``step=50000 loss=0.205``
    """
    log_path = Path(log)
    if not log_path.is_file():
        return {}

    losses: dict[int, float] = {}
    with log_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            lowered = line.lower()
            # Never mix validation/eval metrics into training-loss selection.
            if any(keyword in lowered for keyword in _VALIDATION_KEYWORDS):
                continue

            step_match = STEP.search(line)
            loss_match = LOSS.search(line)
            if step_match is None or loss_match is None:
                continue

            try:
                step = parse_step_number(step_match)
                loss = float(loss_match.group(1))
            except ValueError:
                continue

            if math.isfinite(loss):
                losses[step] = loss

    return losses


def checkpoint_step(path: Path) -> int | None:
    """Extract the numeric training step from a checkpoint directory path.

    Handles layouts such as ``010000``, ``100000``, ``checkpoint_100000``,
    or ``step-50000``.
    """
    for part in reversed(path.parts):
        match = _CHECKPOINT_DIR_PATTERN.fullmatch(part)
        if match:
            return int(match.group(1))
    return None


def _has_symlink_ancestor(path: Path, root: Path) -> bool:
    """Return True if ``path`` or any directory between ``root`` and ``path`` is a symlink."""
    current = path
    while current != root:
        if current.is_symlink():
            return True
        current = current.parent
    return False


def saved_checkpoints(output: Path) -> list[tuple[int, Path]]:
    """Discover real (non-symlink) saved ``pretrained_model`` checkpoints sorted by step."""
    checkpoints_dir = Path(output) / "checkpoints"
    if not checkpoints_dir.is_dir():
        return []

    found: dict[tuple[int, str], tuple[int, Path]] = {}
    for model_dir in checkpoints_dir.rglob("pretrained_model"):
        if not model_dir.is_dir() or _has_symlink_ancestor(model_dir, checkpoints_dir):
            continue
        if not any((model_dir / filename).is_file() for filename in WEIGHTS):
            continue

        # Parse only relative components under ``checkpoints/`` so unrelated
        # numeric parent directories outside the run cannot be mistaken for steps.
        relative_parent = model_dir.parent.relative_to(checkpoints_dir)
        step = checkpoint_step(relative_parent)
        if step is not None:
            found[(step, str(model_dir.resolve()))] = (step, model_dir)

    return sorted(found.values(), key=lambda item: item[0])


def _write_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _update_best_symlink(best_link: Path, target_dir: Path) -> None:
    """Atomically point ``checkpoints/best`` to ``target_dir`` via a relative symlink."""
    if best_link.exists() and not best_link.is_symlink():
        raise FileExistsError(f"Refusing to replace non-symlink: {best_link}")

    pending_link = best_link.with_name("best_pending")
    if pending_link.is_symlink():
        pending_link.unlink()
    elif pending_link.exists():
        raise FileExistsError(f"Unexpected non-symlink at pending path: {pending_link}")

    relative_target = os.path.relpath(target_dir, best_link.parent)
    pending_link.symlink_to(relative_target, target_is_directory=True)
    os.replace(pending_link, best_link)


def select_best(
    output: Path,
    log_interval: int,
    enabled: bool = True,
) -> dict[str, Any] | None:
    """Match saved checkpoints to logged training losses and update ``checkpoints/best``.

    Returns:
        The written diagnostic report dictionary, or ``None`` when disabled.
    """
    if not enabled:
        return None
    if log_interval < 1:
        raise ValueError(f"log_interval must be positive, got {log_interval}")

    output_dir = Path(output)
    losses = parse_losses(output_dir / "lerobot_training.log")
    checkpoints = saved_checkpoints(output_dir)

    # Match each checkpoint to the latest logged training loss at or within
    # ``log_interval`` steps prior to the checkpoint step.
    candidates: list[dict[str, Any]] = []
    for step, model_dir in checkpoints:
        preceding_steps = [
            logged_step
            for logged_step in losses
            if 0 <= (step - logged_step) <= log_interval
        ]
        if preceding_steps:
            loss_step = max(preceding_steps)
            candidates.append(
                {
                    "step": step,
                    "loss_step": loss_step,
                    "loss": losses[loss_step],
                    "path": str(model_dir),
                }
            )

    report: dict[str, Any] = {
        "metric": "train_loss",
        "selection_mode": "min",
        "source": "LeRobot console log",
        "logged_loss_count": len(losses),
        "saved_checkpoint_count": len(checkpoints),
        "candidates": candidates,
        "warning": "Training-loss proxy; not validation-best.",
    }
    report_path = output_dir / "best_checkpoint.json"

    if not candidates:
        report["status"] = "unavailable"
        report["reason"] = (
            "No saved checkpoint matched a preceding finite, step-aligned "
            "training loss within log_interval. Preserve existing weights."
        )
        _write_report(report_path, report)
        print(
            "[Best ACT] No defensible training-best checkpoint; saved weights preserved.",
            flush=True,
        )
        return report

    # Select lowest training loss; break exact ties deterministically by earliest step.
    winner = min(candidates, key=lambda entry: (entry["loss"], entry["step"]))
    _update_best_symlink(output_dir / "checkpoints" / "best", Path(winner["path"]))

    report["status"] = "selected"
    report["winner"] = winner
    _write_report(report_path, report)
    return report