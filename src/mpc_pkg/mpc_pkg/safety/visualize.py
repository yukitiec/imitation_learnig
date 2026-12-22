"""Headless plots and optional MuJoCo offscreen snapshots."""
from pathlib import Path
import numpy as np

def plot_results(joint,task,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(13,5))
    ax=fig.add_subplot(121,projection='3d');q=joint['tcp_pose'];s=joint['safe']
    for flag,color,name in [(True,'#159b65','safe'),(False,'#db554b','danger')]:
        idx=np.flatnonzero(s==flag)[:3000]
        if len(idx):ax.scatter(q[idx,0],q[idx,1],q[idx,2],s=3,c=color,label=name,alpha=.55)
    ax.set(xlabel='TCP X (m)',ylabel='TCP Y (m)',zlabel='TCP Z (m)',title='Joint-sampled task-space projection');ax.legend()
    ax2=fig.add_subplot(122);x=joint['q'];
    for flag,color,name in [(True,'#159b65','safe'),(False,'#db554b','danger')]:
        idx=np.flatnonzero(s==flag)[:3000]
        if len(idx):ax2.scatter(x[idx,0],x[idx,1],s=3,c=color,label=name,alpha=.55)
    ax2.set(xlabel='Shoulder pan (rad)',ylabel='Shoulder lift (rad)',title='Joint-space projection');ax2.legend()
    fig.tight_layout();fig.savefig(out/'safe_set_projections.png',dpi=180);plt.close(fig)
    fig=plt.figure(figsize=(7,5));ax=fig.add_subplot(111,projection='3d');q=task['tcp_pose'];s=task['safe']
    for flag,color,name in [(True,'#159b65','safe'),(False,'#db554b','danger')]:
        idx=np.flatnonzero(s==flag)
        if len(idx):ax.scatter(q[idx,0],q[idx,1],q[idx,2],s=8,c=color,label=name,alpha=.7)
    ax.set(xlabel='TCP X (m)',ylabel='TCP Y (m)',zlabel='TCP Z (m)',title='IK-resolved 6D task-pose samples');ax.legend()
    fig.tight_layout();fig.savefig(out/'task_pose_samples.png',dpi=180);plt.close(fig)

def snapshot_examples(robot,joint,out):
    """Requires functioning EGL/OSMesa; failure does not invalidate dataset."""
    import mujoco
    from PIL import Image
    out=Path(out)
    renderer=mujoco.Renderer(robot.model,height=600,width=800)
    for flag,name in [(True,'safe'),(False,'danger')]:
        idx=np.flatnonzero(joint['safe']==flag)
        if not len(idx):continue
        robot.set_q(joint['q'][idx[0]])
        renderer.update_scene(robot.data)
        Image.fromarray(renderer.render()).save(out/f'robot_{name}.png')
    renderer.close()
