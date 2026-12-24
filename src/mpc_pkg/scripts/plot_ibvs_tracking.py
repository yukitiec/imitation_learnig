"""Standalone publication-style plots from outputs/ibvs_runtime/tracking.csv.

Run: python3 plot_ibvs_tracking.py --csv /workspace/outputs/ibvs_runtime/tracking.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path('/workspace/outputs/ibvs_runtime/tracking.csv'))
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error(f'CSV not found: {args.csv}')
    output = args.output or args.csv.parent / 'plots'
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.csv)
    required = {'stamp_ns','frame_index','camera','object','found','x','y','processing_ms'}
    if missing := required - set(data.columns):
        parser.error(f'Missing CSV columns: {sorted(missing)}')
    data['time_s'] = (pd.to_numeric(data['stamp_ns'], errors='coerce') -
                      pd.to_numeric(data['stamp_ns'], errors='coerce').min()) * 1e-9
    for column in ('x','y','score','processing_ms','sync_error_sec','found'):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors='coerce')
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 18,
                         'axes.labelweight': 'bold', 'xtick.labelsize': 14,
                         'ytick.labelsize': 14, 'legend.fontsize': 13,
                         'font.weight': 'bold'})
    colors = {'ball': 'tab:green', 'racket': 'tab:orange'}

    def style(ax, ylabel):
        ax.set_xlabel('Time (s)', fontsize=18, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=18, fontweight='bold')
        ax.tick_params(axis='both', labelsize=14, width=1.8, length=6)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight('bold')
        ax.grid(alpha=.25)

    for camera in sorted(data['camera'].dropna().unique()):
        subset = data[data.camera == camera].sort_values('time_s')
        for field, ylabel in [('x','Horizontal position (px)'),('y','Vertical position (px)')]:
            fig, ax = plt.subplots(figsize=(11, 5))
            for name in ('ball','racket'):
                part = subset[subset.object == name].copy()
                part.loc[part.found != 1, field] = np.nan
                ax.plot(part.time_s, part[field], label=name.capitalize(),
                        color=colors[name], linewidth=2)
            style(ax, ylabel)
            ax.legend(frameon=False)
            fig.tight_layout();fig.savefig(output/f'{camera}_{field}.png',dpi=args.dpi);plt.close(fig)
        fig, ax = plt.subplots(figsize=(11,5))
        for name in ('ball','racket'):
            part=subset[subset.object==name]
            ax.step(part.time_s,part.found,where='post',label=name.capitalize(),color=colors[name],linewidth=1.5)
        style(ax,'Detected (0/1)');ax.set_yticks([0,1]);ax.legend(frameon=False)
        fig.tight_layout();fig.savefig(output/f'{camera}_detections.png',dpi=args.dpi);plt.close(fig)
        ball=subset[subset.object=='ball']
        if 'score' in ball and ball.score.notna().any():
            fig,ax=plt.subplots(figsize=(11,5));ax.plot(ball.time_s,ball.score,color=colors['ball'],linewidth=1.5)
            style(ax,'Ball ZNCC score');fig.tight_layout();fig.savefig(output/f'{camera}_ball_score.png',dpi=args.dpi);plt.close(fig)
        # Processing time is duplicated for ball/racket in each camera frame.
        # Deduplicate before plotting or computing performance statistics.
        times=subset.drop_duplicates(subset=['stamp_ns','frame_index'])
        fig,ax=plt.subplots(figsize=(11,5));ax.plot(times.time_s,times.processing_ms,color='tab:blue',linewidth=1.5)
        style(ax,'Processing time (ms)');fig.tight_layout()
        fig.savefig(output/f'{camera}_processing_ms.png',dpi=args.dpi);plt.close(fig)
    if 'sync_error_sec' in data and data.sync_error_sec.notna().any():
        unique=data.drop_duplicates(subset=['stamp_ns','frame_index']).sort_values('time_s')
        fig,ax=plt.subplots(figsize=(11,5));ax.plot(unique.time_s,unique.sync_error_sec*1000,color='tab:purple',linewidth=1.5)
        style(ax,'Camera sync error (ms)');fig.tight_layout()
        fig.savefig(output/'camera_sync_error_ms.png',dpi=args.dpi);plt.close(fig)
    print(f'Saved figures to {output}')

if __name__=='__main__':
    main()
