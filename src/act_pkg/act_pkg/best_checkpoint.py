"""Select an existing LeRobot checkpoint using logged training loss.

This is a training-loss proxy, not validation or exact checkpoint-step loss.
Never label a checkpoint best when log alignment cannot be established.
"""
from __future__ import annotations
import json
import math
import os
import re
from pathlib import Path

STEP = re.compile(r'\b(?:step|steps|update|updates)\s*[:=]\s*(\d+)', re.I)
LOSS = re.compile(r'\b(?:train[/_]loss|loss)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)', re.I)
WEIGHTS = ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')


def select_best(output: Path, log_interval: int, enabled: bool = True) -> dict | None:
    if not enabled:
        return None
    log = output / 'lerobot_training.log'
    if not log.is_file():
        raise FileNotFoundError(log)
    losses = {}
    for line in log.read_text(encoding='utf-8', errors='replace').splitlines():
        if 'eval/loss' in line.lower() or 'validation_loss' in line.lower():
            continue
        step, loss = STEP.search(line), LOSS.search(line)
        if step and loss:
            value = float(loss.group(1))
            if math.isfinite(value):
                losses[int(step.group(1))] = value
    if not losses:
        raise RuntimeError('No step-aligned training losses in LeRobot console log')
    candidates = []
    for path in output.rglob('pretrained_model'):
        if path.is_symlink() or not path.is_dir():
            continue
        if not any((path / filename).is_file() for filename in WEIGHTS):
            continue
        step = next((int(p.name) for p in path.parents if p.name.isdecimal()), None)
        if step is None:
            continue
        eligible = [s for s in losses if 0 <= step - s <= log_interval]
        if eligible:
            loss_step = max(eligible)
            candidates.append({'step': step, 'loss_step': loss_step,
                               'loss': losses[loss_step], 'path': str(path)})
    if not candidates:
        raise RuntimeError('Saved checkpoints could not be matched to logged training losses')
    winner = min(candidates, key=lambda row: row['loss'])
    best = output / 'checkpoints' / 'best'
    best.parent.mkdir(parents=True, exist_ok=True)
    if best.is_symlink():
        best.unlink()
    elif best.exists():
        raise FileExistsError(f'Refusing to replace {best}')
    best.symlink_to(os.path.relpath(winner['path'], best.parent), target_is_directory=True)
    report = {'metric': 'train_loss', 'selection_mode': 'min', 'winner': winner,
              'candidates': candidates, 'source': 'LeRobot console log',
              'warning': 'Nearest preceding logged training loss, not validation loss'}
    (output / 'best_checkpoint.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report
