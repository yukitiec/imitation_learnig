"""Compare synchronized GELLO/UR5e joint angles and differentiated velocities.

Run inside your ACT environment: python3 compare_gello_robot.py --csv /workspace/datasets/raw/episode_000002/data.csv
Uses act_pkg.common exactly as the training converter does. Never modifies the input CSV.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from act_pkg.common import finite_difference, lowpass_zero_phase

JOINTS = ('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')


def load_trajectory(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        rows = list(reader)
    required = {'time'} | {f'{name}_{i}' for name in ('q_robot','q_gello') for i in range(6)}
    missing = sorted(required-fields)
    if missing:
        raise ValueError(f'Missing CSV columns: {missing}')
    if len(rows) < 5:
        raise ValueError('At least five samples are required')
    try:
        t = np.asarray([float(r['time']) for r in rows], dtype=np.float64)
        robot = np.asarray([[float(r[f'q_robot_{i}']) for i in range(6)] for r in rows])
        gello = np.asarray([[float(r[f'q_gello_{i}']) for i in range(6)] for r in rows])
    except (ValueError, TypeError) as exc:
        raise ValueError('CSV contains invalid joint positions or timestamps') from exc
    if not (np.isfinite(t).all() and np.isfinite(robot).all() and np.isfinite(gello).all()):
        raise ValueError('Non-finite timestamps or joint positions')
    if np.any(np.diff(t) <= 0):
        raise ValueError('time must be strictly increasing')
    return t, robot, gello


def velocities(q, t, cutoff_hz):
    """Exactly match ACT converter differentiation and zero-phase filtering."""
    dq = finite_difference(q, t)
    sample_hz = 1.0 / np.median(np.diff(t))
    return lowpass_zero_phase(dq, cutoff_hz, sample_hz)


def plot_six(t, a, b, names, ylabel, title, output):
    fig, axes = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(t, a[:,j], label='UR5e robot', linewidth=1.5)
        ax.plot(t, b[:,j], label='GELLO', linewidth=1.3, alpha=.85)
        ax.set_title(names[j]);ax.set_ylabel(ylabel);ax.grid(alpha=.25)
        if j >= 4: ax.set_xlabel('Time [s]')
    axes.flat[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description='Plot GELLO and UR5e joint positions and velocities')
    parser.add_argument('--csv',required=True,type=Path)
    parser.add_argument('--output-dir',type=Path,default=Path('/workspace/outputs/gello_robot_comparison'))
    parser.add_argument('--lowpass-hz',type=float,default=20.0,
                        help='ACT fourth-order zero-phase Butterworth cutoff [Hz]; 0 disables')
    parser.add_argument('--max-velocity',type=float,default=3.14,
                        help='Diagnostic absolute joint-speed threshold [rad/s]')
    args=parser.parse_args(argv)
    t,robot,gello=load_trajectory(args.csv)
    cutoff=args.lowpass_hz
    vr=velocities(robot,t,cutoff);vg=velocities(gello,t,cutoff)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    plot_six(t,vr,vg,JOINTS,'Joint velocity [rad/s]',
             'Joint velocity: measured robot vs GELLO-derived',args.output_dir/'01_joint_velocity.png')
    plot_six(t,robot,gello,JOINTS,'Joint position [rad]',
             'Joint positions: robot vs GELLO',args.output_dir/'02_joint_position.png')
    metrics={'csv':str(args.csv),'samples':len(t),'duration_sec':float(t[-1]-t[0]),
             'median_sample_rate_hz':float(1/np.median(np.diff(t))),
             'velocity_lowpass_hz':cutoff,'diagnostic_velocity_threshold_rad_s':args.max_velocity,
             'per_joint':{name:{'robot_peak_abs_qdot':float(np.max(np.abs(vr[:,j]))),
                                 'gello_peak_abs_qdot':float(np.max(np.abs(vg[:,j]))),
                                 'robot_qdot_rms':float(np.sqrt(np.mean(vr[:,j]**2))),
                                 'gello_qdot_rms':float(np.sqrt(np.mean(vg[:,j]**2))),
                                 'gello_qdot_exceedance_fraction':float(np.mean(np.abs(vg[:,j])>args.max_velocity)),
                                 'position_rmse_rad':float(np.sqrt(np.mean((robot[:,j]-gello[:,j])**2)))}
                          for j,name in enumerate(JOINTS)}}
    (args.output_dir/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
    print('Figures:',args.output_dir/'01_joint_velocity.png',args.output_dir/'02_joint_position.png')

if __name__=='__main__':
    main()
