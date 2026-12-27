from __future__ import annotations
from pathlib import Path
import numpy as np
LABELS=('shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3')
def six_panel(x,primary,path,title,ylabel,secondary=None):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 x=np.asarray(x);primary=np.asarray(primary)
 if primary.shape!=(len(x),6):raise ValueError('Plot requires [T,6]')
 fig,axes=plt.subplots(3,2,figsize=(16,12),sharex=True)
 for j,ax in enumerate(axes.flat):
  ax.plot(x,primary[:,j],label='Recorded' if secondary is not None else 'Value')
  if secondary is not None:ax.plot(x,np.asarray(secondary)[:,j],label='Reconstructed')
  ax.set_title(LABELS[j]);ax.set_ylabel(ylabel);ax.grid(alpha=.25)
  if j==0:ax.legend()
 for ax in axes[-1]:ax.set_xlabel('Elapsed time [s]')
 fig.suptitle(title);fig.tight_layout();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fig.savefig(path,dpi=160);plt.close(fig)
