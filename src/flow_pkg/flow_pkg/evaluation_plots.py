"""Publication-scale, six-axis Flow Matching evaluation plots (Agg backend)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3')
FT = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
FT_UNITS = ('N', 'N', 'N', 'N m', 'N m', 'N m')


def six_panel(x, primary, destination, title, labels, units, *, secondary=None,
              primary_name='Ground truth', secondary_name='Prediction'):
    x = np.asarray(x, dtype=float)
    primary = np.asarray(primary, dtype=float)
    if primary.ndim != 2 or primary.shape != (len(x), 6):
        raise ValueError(f'Expected [N,6] values, got {primary.shape}')
    if secondary is not None:
        secondary = np.asarray(secondary, dtype=float)
        if secondary.shape != primary.shape:
            raise ValueError('Secondary shape mismatch')
    fig, axes = plt.subplots(3, 2, figsize=(20, 15), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(x, primary[:, j], linewidth=2.8, label=primary_name)
        if secondary is not None:
            ax.plot(x, secondary[:, j], '--', linewidth=2.5, label=secondary_name)
        ax.set_title(labels[j], fontsize=20, fontweight='bold')
        ax.set_ylabel(units[j], fontsize=18, fontweight='bold')
        ax.tick_params(labelsize=15, width=1.8, length=6)
        ax.grid(alpha=.30, linewidth=1.2)
        for tick in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            tick.set_fontweight('bold')
        for spine in ax.spines.values():
            spine.set_linewidth(1.7)
        if j == 0:
            legend = ax.legend(fontsize=16)
            for text in legend.get_texts():
                text.set_fontweight('bold')
        if j >= 4:
            ax.set_xlabel('Elapsed time [s]', fontsize=18, fontweight='bold')
    fig.suptitle(title, fontsize=25, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, .96))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return str(destination)


def integrate_velocity(initial, velocity, times):
    velocity = np.asarray(velocity, dtype=float)
    times = np.asarray(times, dtype=float)
    result = np.empty_like(velocity)
    result[0] = initial
    result[1:] = initial + np.cumsum(.5 * (velocity[:-1] + velocity[1:]) * np.diff(times)[:, None], axis=0)
    return result


def raw_positions(raw_root, episode):
    path = Path(raw_root) / episode / 'data.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f'Insufficient rows: {path}')
    time_key = 'time' if 'time' in rows[0] else 'elapsed_time'
    columns = [f'q_robot_{i}' for i in range(6)]
    if not all(key in rows[0] for key in columns):
        raise ValueError(f'Missing q_robot columns: {path}')
    times = np.array([float(row[time_key]) for row in rows])
    joints = np.array([[float(row[key]) for key in columns] for row in rows])
    if not np.isfinite(times).all() or not np.isfinite(joints).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'Invalid trajectory: {path}')
    return times, joints


def action_figures(root, target, prediction, std, fps):
    root = Path(root)
    x = np.arange(len(target)) / fps
    files = []
    files.append(six_panel(x, target, root/'action_prediction.png', 'Flow Matching: action prediction',
                           JOINTS, ('Joint velocity [rad/s]',)*6, secondary=prediction))
    files.append(six_panel(x, prediction-target, root/'action_prediction_error.png',
                           'Flow Matching: action error', JOINTS, ('Error [rad/s]',)*6,
                           primary_name='Prediction - ground truth'))
    files.append(six_panel(x, std, root/'sample_uncertainty.png',
                           'Flow Matching: sampling uncertainty', JOINTS, ('Std. dev. [rad/s]',)*6,
                           primary_name='Sample standard deviation'))
    return files


def reconstruction_figures(root, episode, times, joints, velocities):
    length = min(len(times), len(velocities))
    if length < 2:
        return [], None
    times, joints, velocities = times[:length], joints[:length], velocities[:length]
    reconstructed = integrate_velocity(joints[0], velocities, times)
    root = Path(root)
    files = [six_panel(times, joints, root/f'{episode}_joint_reconstruction.png',
                       f'Joint-angle reconstruction: {episode}', JOINTS,
                       ('Joint angle [rad]',)*6, secondary=reconstructed,
                       secondary_name='Reconstructed'),
             six_panel(times, reconstructed-joints, root/f'{episode}_joint_reconstruction_error.png',
                       f'Joint-angle reconstruction error: {episode}', JOINTS,
                       ('Error [rad]',)*6, primary_name='Reconstructed - ground truth')]
    return files, np.sqrt(np.mean((reconstructed-joints)**2, axis=0)).tolist()


def force_figures(root, targets, predictions, valid, fps):
    """Plots are generated only for genuine model predictions, never placeholders."""
    target = np.asarray(targets)
    predicted = np.asarray(predictions)
    mask = np.asarray(valid, dtype=bool)
    if target.shape != predicted.shape or target.ndim != 3 or target.shape[-1] != 6:
        raise ValueError('Expected matched [N,H,6] future F/T predictions')
    if mask.shape != target.shape[:2]:
        raise ValueError('Invalid future F/T mask')
    horizon = target.shape[1]
    mae = np.full((horizon, 6), np.nan)
    rmse = np.full((horizon, 6), np.nan)
    for step in range(horizon):
        if mask[:, step].any():
            err = predicted[mask[:, step], step] - target[mask[:, step], step]
            mae[step] = np.abs(err).mean(axis=0)
            rmse[step] = np.sqrt(np.square(err).mean(axis=0))
    x = (np.arange(horizon)+1)/fps
    root = Path(root)
    files = [six_panel(x, mae, root/'force_prediction_mae_by_horizon.png',
                       'Future F/T prediction MAE', FT, tuple(f'MAE [{u}]' for u in FT_UNITS), primary_name='MAE'),
             six_panel(x, rmse, root/'force_prediction_rmse_by_horizon.png',
                       'Future F/T prediction RMSE', FT, tuple(f'RMSE [{u}]' for u in FT_UNITS), primary_name='RMSE')]
    first = mask[:, 0]
    if first.any():
        tx = np.arange(first.sum())/fps
        files.append(six_panel(tx, target[first, 0], root/'force_prediction_t_plus_1.png',
                               'Future F/T at t+1', FT, tuple(f'{a} [{u}]' for a,u in zip(FT,FT_UNITS)),
                               secondary=predicted[first, 0]))
        files.append(six_panel(tx, predicted[first, 0]-target[first, 0],
                               root/'force_prediction_error_t_plus_1.png',
                               'Future F/T error at t+1', FT, tuple(f'Error [{u}]' for u in FT_UNITS),
                               primary_name='Prediction - ground truth'))
    return files
