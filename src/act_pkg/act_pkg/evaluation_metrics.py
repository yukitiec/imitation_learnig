"""Shared, episode-aware evaluation metrics for UR5e policies."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import numpy as np


def hit_events(path: Path) -> dict[int, tuple[float, int]]:
    result = {}
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            episode = int(row['idx_episode'])
            if episode in result:
                raise ValueError(f'Duplicate impact episode {episode}')
            result[episode] = (float(row['hit_time']), int(row['hit_frame_index']))
    missing = set(range(101, 125)) - set(result)
    if missing:
        raise ValueError(f'Missing impact events: {sorted(missing)}')
    return result


def condition(episode: int) -> str:
    if 101 <= episode <= 108:
        return 'C1_seen_positions_dark'
    if 109 <= episode <= 116:
        return 'C2_unseen_positions_normal'
    if 117 <= episode <= 124:
        return 'C3_unseen_positions_dark'
    raise ValueError(f'Unexpected episode: {episode}')


def quantiles(values: np.ndarray) -> dict:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError('No finite metric samples')
    return dict(count=len(a), minimum=float(a.min()), q1=float(np.quantile(a, .25)),
                median=float(np.median(a)), q3=float(np.quantile(a, .75)),
                maximum=float(a.max()), mean=float(a.mean()),
                rmse=float(np.sqrt(np.mean(a*a))))


def integrate_velocity(q0: np.ndarray, velocity: np.ndarray, times: np.ndarray) -> np.ndarray:
    velocity = np.asarray(velocity, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if velocity.shape != (len(times), 6) or not np.all(np.diff(times) > 0):
        raise ValueError('Invalid integration shape or timestamps')
    q = np.empty_like(velocity)
    q[0] = q0
    q[1:] = q0 + np.cumsum(.5*(velocity[:-1]+velocity[1:])*np.diff(times)[:, None], axis=0)
    return q


def pose_errors(q_gt: np.ndarray, q_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from act_pkg.robot.ur5e_fk import URCustom
    fk = URCustom()
    gt = np.stack([fk.compute_pose7(q) for q in q_gt])
    pred = np.stack([fk.compute_pose7(q) for q in q_pred])
    pos_mm = 1000*np.linalg.norm(pred[:, :3]-gt[:, :3], axis=1)
    qa, qb = gt[:, 3:], pred[:, 3:]
    qa = qa/np.linalg.norm(qa, axis=1, keepdims=True)
    qb = qb/np.linalg.norm(qb, axis=1, keepdims=True)
    angle_deg = np.degrees(2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), 0, 1)))
    return pos_mm, angle_deg


def compute_episode_metrics(times: np.ndarray, q_gt: np.ndarray, velocity: np.ndarray,
                            hit_time: float, velocity_target: np.ndarray | None = None) -> tuple[dict, dict]:
    q_pred = integrate_velocity(q_gt[0], velocity, times)
    pos, orient = pose_errors(q_gt, q_pred)
    angle = np.abs(q_pred-q_gt)
    series = {'joint_angle_mae_rad': angle.mean(axis=1),
              'ee_position_mm': pos, 'ee_orientation_deg': orient}
    for j in range(6):
        series[f'joint_{j}_abs_error_rad'] = angle[:, j]
    if velocity_target is not None:
        series['joint_velocity_mae_rad_s'] = np.mean(np.abs(velocity-velocity_target), axis=1)
    windows = {'overall': np.ones(len(times), dtype=bool),
               'hitting_pm2s': np.abs(times-hit_time) <= 2.0}
    if not windows['hitting_pm2s'].any():
        raise ValueError('Impact window contains no samples')
    return {window: {key: quantiles(value[mask]) for key, value in series.items()}
            for window, mask in windows.items()}, series


def read_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with (path/'data.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    times = np.asarray([float(r['time']) for r in rows])
    frames = np.asarray([int(r['frame_index']) for r in rows])
    joints = np.asarray([[float(r[f'q_robot_{j}']) for j in range(6)] for r in rows])
    if len(times) < 3 or not np.all(np.diff(times) > 0) or not np.all(np.isfinite(joints)):
        raise ValueError(f'Invalid raw episode: {path}')
    return times, frames, joints
