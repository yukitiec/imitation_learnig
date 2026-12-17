"""Best checkpoint tracking for direct force-dreaming ACT training."""
from __future__ import annotations
import json
import math
from pathlib import Path


class BestDreamingCheckpoint:
    """Select lowest rolling ACT training loss among numbered checkpoints."""
    def __init__(self, output: Path, window: int = 100):
        if window < 1:
            raise ValueError('best_window_steps must be positive')
        self.output = output
        self.window = window
        self.values: list[float] = []
        self.best = float('inf')
        self.step: int | None = None

    def observe(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError('Nonfinite ACT training loss')
        self.values.append(value)
        if len(self.values) > self.window:
            self.values.pop(0)

    def consider(self, step: int) -> bool:
        if not self.values:
            raise RuntimeError('No training losses observed')
        score = sum(self.values) / len(self.values)
        if score >= self.best:
            return False
        target = self.output / 'checkpoints' / f'{step:06d}'
        if not (target / 'pretrained_model').is_dir() or not (target / 'force_dream_head.pt').is_file():
            raise RuntimeError(f'Incomplete force dreaming checkpoint: {target}')
        best = self.output / 'checkpoints' / 'best'
        if best.is_symlink():
            best.unlink()
        elif best.exists():
            raise FileExistsError(f'Refusing to replace {best}')
        best.symlink_to(target.name, target_is_directory=True)
        self.best, self.step = score, step
        (self.output / 'checkpoints' / 'best_metric.json').write_text(json.dumps({
            'metric': 'rolling_train_act_loss', 'score': score, 'step': step,
            'window_steps': self.window, 'selection_source': 'training',
        }, indent=2) + '\n', encoding='utf-8')
        print(f'[Best Force Dreaming ACT] step={step} act_loss={score:.6f}', flush=True)
        return True
