"""Conservative, non-destructive LeRobot ACT checkpoint selection.

Only select a training-best checkpoint when saved weights can be matched to
finite, step-aligned training losses. Otherwise retain all checkpoints and
write a diagnostic report; never invent a best checkpoint.
"""
from __future__ import annotations
import json
import math
import os
import re
from pathlib import Path

WEIGHTS = ('model.safetensors', 'pytorch_model.bin', 'model.pt', 'model.pth')
NUMBER = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
# Supports LeRobot step formats:
# step:1000, step=1000, step:25K, step:100K
STEP = re.compile(
    r'\b(?:step|steps|update|updates)'
    r'\s*[:= ]\s*'
    r'(\d+(?:\.\d+)?)'
    r'([KkMm]?)\b',
    re.I,
)
LOSS = re.compile(r'\b(?:train[/_]loss|loss)\s*[:= ]\s*' + NUMBER, re.I)


def parse_step_number(match: re.Match[str]) -> int:
    """Convert LeRobot abbreviated step counts into integers."""

    value = float(match.group(1))
    suffix = match.group(2).upper()

    multiplier = {
        "": 1,
        "K": 1_000,
        "M": 1_000_000,
    }[suffix]

    result = value * multiplier

    if not math.isfinite(result):
        raise ValueError("Non-finite training step")

    if not result.is_integer():
        raise ValueError(
            f"Training step is not an integer: {match.group(0)}"
        )

    return int(result)

def parse_losses(log: Path) -> dict[int, float]:
    """
    Extract step-aligned training losses from LeRobot logs.

    Supported examples:
        step:25K loss:0.250
        step:100K loss:0.182
        step=50000 loss=0.205
    """

    if not log.is_file():
        return {}

    losses: dict[int, float] = {}

    with log.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as stream:

        for line in stream:

            lowered = line.lower()

            # Exclude validation metrics.
            if any(
                keyword in lowered
                for keyword in (
                    "eval/loss",
                    "validation_loss",
                    "val/loss",
                )
            ):
                continue

            step_match = STEP.search(line)
            loss_match = LOSS.search(line)

            if step_match is None or loss_match is None:
                continue

            step = parse_step_number(step_match)
            loss = float(loss_match.group(1))

            if not math.isfinite(loss):
                continue

            losses[step] = loss

    return losses


def checkpoint_step(path: Path) -> int | None:
    # LeRobot layouts may use 010000, 100000, or checkpoint_100000.
    for part in reversed(path.parts):
        match = re.fullmatch(r'(?:checkpoint[_-]|step[_-])?(\d+)', part, re.I)
        if match:
            return int(match.group(1))
    return None


def saved_checkpoints(output: Path) -> list[tuple[int, Path]]:
    found = {}
    for path in (output / 'checkpoints').rglob('pretrained_model') if (output/'checkpoints').is_dir() else []:
        if path.is_symlink() or not path.is_dir() or not any((path/n).is_file() for n in WEIGHTS):
            continue
        step = checkpoint_step(path.parent)
        if step is not None:
            found[(step,str(path.resolve()))] = (step,path)
    return sorted(found.values(), key=lambda item:item[0])


def select_best(output: Path, log_interval: int, enabled: bool = True) -> dict | None:
    if not enabled:
        return None
    if log_interval < 1:
        raise ValueError('log_interval must be positive')
    output = Path(output)
    losses = parse_losses(output/'lerobot_training.log')
    checkpoints = saved_checkpoints(output)
    candidates = []
    for step, path in checkpoints:
        preceding = [s for s in losses if 0 <= step-s <= log_interval]
        if preceding:
            loss_step = max(preceding)
            candidates.append({'step':step,'loss_step':loss_step,
                               'loss':losses[loss_step],'path':str(path)})
    report = {'metric':'train_loss','selection_mode':'min',
              'source':'LeRobot console log', 'logged_loss_count':len(losses),
              'saved_checkpoint_count':len(checkpoints), 'candidates':candidates,
              'warning':'Training-loss proxy; not validation-best.'}
    if not candidates:
        report['status']='unavailable'
        report['reason']=('No saved checkpoint matched a preceding finite, step-aligned '
                          'training loss within log_interval. Preserve existing weights.')
        (output/'best_checkpoint.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('[Best ACT] No defensible training-best checkpoint; saved weights preserved.',flush=True)
        return report
    winner = min(candidates,key=lambda x:x['loss'])
    best = output/'checkpoints'/'best'
    if best.exists() and not best.is_symlink():
        raise FileExistsError(f'Refusing to replace non-symlink {best}')
    pending = best.with_name('best_pending')
    if pending.is_symlink(): pending.unlink()
    elif pending.exists(): raise FileExistsError(f'Unexpected {pending}')
    pending.symlink_to(os.path.relpath(winner['path'],best.parent),target_is_directory=True)
    os.replace(pending,best)
    report.update(status='selected',winner=winner)
    (output/'best_checkpoint.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
