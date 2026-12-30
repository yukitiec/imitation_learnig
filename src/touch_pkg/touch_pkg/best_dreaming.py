"""Rolling-ACT-loss best checkpoint tracker for Force-Dreaming ACT training.

Even though the auxiliary wrench head shapes gradients throughout training,
checkpoint selection uses the rolling primary ACT loss alone so the chosen
checkpoint prioritizes action imitation quality.
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path


class BestDreamingCheckpoint:
    """Track lowest rolling ACT training loss across numbered checkpoints."""

    def __init__(self, output: Path, window: int = 100) -> None:
        if isinstance(window, bool) or window < 1:
            raise ValueError(f"best_window_steps must be positive, got {window!r}")
        self.output = Path(output)
        self.window = int(window)
        self.values: deque[float] = deque(maxlen=self.window)
        self.best: float = float("inf")
        self.step: int | None = None

    def observe(self, value: float) -> None:
        """Record one step's scalar ACT training loss."""
        scalar = float(value)
        if not math.isfinite(scalar):
            raise ValueError(f"Nonfinite ACT training loss: {value!r}")
        self.values.append(scalar)

    def _update_best_symlink(self, target_name: str) -> None:
        """Atomically update ``checkpoints/best`` to point to ``target_name``."""
        checkpoints_dir = self.output / "checkpoints"
        best_link = checkpoints_dir / "best"
        if best_link.exists() and not best_link.is_symlink():
            raise FileExistsError(f"Refusing to replace non-symlink: {best_link}")

        pending_link = checkpoints_dir / "best_pending"
        if pending_link.is_symlink():
            pending_link.unlink()
        elif pending_link.exists():
            raise FileExistsError(f"Unexpected non-symlink at {pending_link}")

        pending_link.symlink_to(target_name, target_is_directory=True)
        os.replace(pending_link, best_link)

    def consider(self, step: int) -> bool:
        """Evaluate the checkpoint saved at ``step`` and update ``checkpoints/best`` if improved."""
        if not self.values:
            raise RuntimeError("No training losses observed before consider()")

        score = sum(self.values) / len(self.values)
        if score >= self.best:
            return False

        target = self.output / "checkpoints" / f"{step:06d}"
        if not (target / "pretrained_model").is_dir() or not (
            target / "force_dream_head.pt"
        ).is_file():
            raise RuntimeError(f"Incomplete force dreaming checkpoint: {target}")

        self._update_best_symlink(target.name)
        self.best = score
        self.step = step

        metric_path = self.output / "checkpoints" / "best_metric.json"
        metric_path.write_text(
            json.dumps(
                {
                    "metric": "rolling_train_act_loss",
                    "score": score,
                    "step": step,
                    "window_steps": self.window,
                    "selection_source": "training",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[Best Force Dreaming ACT] step={step} act_loss={score:.6f}",
            flush=True,
        )
        return True