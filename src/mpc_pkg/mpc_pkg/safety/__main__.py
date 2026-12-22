import argparse
from pathlib import Path
import json
import numpy as np
import yaml
from .model import Robot
from .search import run
from .visualize import plot_results,snapshot_examples

def main():
    p=argparse.ArgumentParser(description='Offline UR5e safety sampling')
    p.add_argument('--config',required=True)
    p.add_argument('--no-snapshots',action='store_true')
    args=p.parse_args()
    with open(args.config,encoding='utf-8') as f:cfg=yaml.safe_load(f)
    robot=Robot(cfg)
    out=Path(cfg['output']['directory']).expanduser();out.mkdir(parents=True,exist_ok=True)
    joint,task=run(robot,cfg)
    np.savez_compressed(out/'joint_safe_set.npz',**joint)
    np.savez_compressed(out/'task_safe_set.npz',**task)
    plot_results(joint,task,out)
    if not args.no_snapshots:
        try:snapshot_examples(robot,joint,out)
        except Exception as exc:print(f'Offscreen snapshots unavailable: {exc}')
    summary={'joint_samples':len(joint['q']),'joint_safe':int(joint['safe'].sum()),
             'joint_dangerous':int((~joint['safe']).sum()),
             'task_ik_attempts':len(task['ik_success']),
             'task_ik_success':int(task['ik_success'].sum()),
             'task_safe':int(task['safe'].sum()),'task_dangerous':int((~task['safe']).sum()),
             'notes':'Sampled projections only; conservative environment bounds; not safety certified.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));print('Saved to',out)
if __name__=='__main__':main()
