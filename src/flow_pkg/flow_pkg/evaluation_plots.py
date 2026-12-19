"""Condition/subsetting boxplots; Q4 is reported as maximum, not a quartile."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def boxplot(distributions,title,unit,path):
    names=list(distributions)
    if any(not distributions[k] for k in names):raise ValueError('Empty plot group')
    fig,ax=plt.subplots(figsize=(max(9,len(names)*1.15),6))
    ax.boxplot([distributions[k] for k in names],tick_labels=names,showfliers=False)
    ax.set_ylabel(unit);ax.set_title(title);ax.grid(axis='y',alpha=.3)
    ax.tick_params(axis='x',rotation=45)
    fig.tight_layout();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180);plt.close(fig)


def wrench_series_plot(times, predicted, measured, hit_time, destination, title):
    """Six component traces with physical units and an impact-window marker."""
    import numpy as np
    t=np.asarray(times);p=np.asarray(predicted);y=np.asarray(measured)
    if p.shape!=y.shape or p.shape!=(len(t),6):raise ValueError('Invalid wrench plot arrays')
    labels=('Fx','Fy','Fz','Tx','Ty','Tz')
    fig,axes=plt.subplots(3,2,figsize=(16,12),sharex=True)
    for j,ax in enumerate(axes.flat):
        ax.plot(t,y[:,j],label='Measured',linewidth=1.8)
        ax.plot(t,p[:,j],label='Predicted',linewidth=1.5,alpha=.85)
        ax.axvspan(hit_time-.5,hit_time+.5,color='orange',alpha=.12)
        ax.axvline(hit_time,color='black',linestyle=':',linewidth=1)
        ax.set_ylabel(f'{labels[j]} [{"N" if j<3 else "Nm"}]')
        ax.grid(alpha=.2)
        if j==0:ax.legend()
    for ax in axes[-1]:ax.set_xlabel('Time [s]')
    fig.suptitle(title);fig.tight_layout()
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=180);plt.close(fig)


def wrench_error_boxplots(rows,root):
    """Per-axis absolute error distributions, grouped by protocol and window."""
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in rows:
        for window,inside in [('overall',True),('impact_pm0p5s',abs(r['time_s']-r['hit_time_s'])<=.5)]:
            if inside:
                for axis in ('fx','fy','fz','tx','ty','tz'):
                    grouped[(r['protocol'],window,axis)].append(abs(r[f'{axis}_error']))
    for (protocol,window,axis),values in grouped.items():
        boxplot({axis:values},f'{protocol}: {axis} {window}',
                'Absolute error [N]' if axis.startswith('f') else 'Absolute error [Nm]',
                Path(root)/f'{protocol}_{window}_{axis}_boxplot.png')
