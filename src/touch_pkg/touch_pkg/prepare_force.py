"""Prepare aligned 12D force states and configurable velocity action labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .step7_config import load_yaml, validate_step7_config
from .dataset_validator import episode_arrays, action_settings
from .force import concatenate_state, process_ft


def prepare(config_path: str, raw_root: str, output_root: str, overwrite: bool=False) -> None:
    document=load_yaml(config_path)
    spec=validate_step7_config(document)
    source,cutoff,limits=action_settings(document)
    root=Path(raw_root).expanduser().resolve()
    output=Path(output_root).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    episodes=sorted(p for p in root.glob('episode_*') if p.is_dir())
    if len(episodes)<2:
        raise ValueError('At least two episodes are required')
    items=[]
    for directory in episodes:
        robot,ft,action,indices,metadata=episode_arrays(directory,action_source=source,
            action_lowpass_hz=cutoff,action_abs_limits=limits)
        calibrated,bias=process_ft(ft,spec)
        state=concatenate_state(robot,calibrated)
        if len(state)!=len(action) or len(indices)!=len(action):
            raise ValueError(f'{directory}: alignment mismatch')
        target=output/f'{directory.name}.npz'
        if target.exists() and not overwrite:
            raise FileExistsError(f'{target} exists; pass --overwrite')
        np.savez_compressed(target,observation_state=state.astype(np.float32),
            observation_q_robot=robot.astype(np.float32),
            observation_ft=calibrated.astype(np.float32),
            action=action.astype(np.float32),ft_bias=bias.astype(np.float32),
            source_row_indices=indices.astype(np.int64))
        items.append({'episode':directory.name,'frames':len(state),
            'source_row_indices_first':int(indices[0]),
            'source_row_indices_last':int(indices[-1]),'ft_bias':bias.tolist(),**metadata})
    manifest={'schema_version':5,'phase':4,'step':7,
        'action_source':source,'action_lowpass_hz':cutoff,'action_units':'rad/s',
        'normalization':{'offline_standardization_applied':False,
                         'owner':'LeRobot ACT','mode':'MEAN_STD'},
        'alignment':{'index_name':'source_row_indices','index_base':0,
                     'meaning':'zero-based local raw data.csv row index before F/T filtering'},
        'episodes':items}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


def main(argv: list[str]|None=None)->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--raw-root',required=True)
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args(argv)
    prepare(args.config,args.raw_root,args.output_root,args.overwrite)

if __name__=='__main__':
    main()
