"""Touch Step 7 data validation with explicit velocity-label provenance.

q_robot is always the proprioceptive state. Actions are differentiated from
q_gello or q_robot using the exact ACT common.py functions. Optical-flow
images are created later by the Touch LeRobot converter, not here.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
from act_pkg.common import finite_difference, lowpass_zero_phase
from .step7_config import load_yaml, validate_step7_config
from .force import ForceTorqueSpec, concatenate_state, process_ft

DOF = 6
Q_ROBOT_COLUMNS = tuple(f'q_robot_{i}' for i in range(DOF))
Q_GELLO_COLUMNS = tuple(f'q_gello_{i}' for i in range(DOF))
FT_COLUMNS = ('fx','fy','fz','tx','ty','tz')
ACTION_SOURCES = ('q_gello_velocity','q_robot_velocity')


def _read_csv_rows(path: Path) -> list[dict[str,str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='',encoding='utf-8') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f'Missing CSV header: {path}')
        rows=list(reader)
    if len(rows)<3:
        raise ValueError(f'At least 3 CSV rows required: {path}')
    return rows


def _matrix(rows: Sequence[dict[str,str]], columns: Sequence[str], path: Path) -> np.ndarray:
    missing=[name for name in columns if name not in rows[0]]
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    try:
        return np.asarray([[float(row[name]) for name in columns] for row in rows],dtype=np.float64)
    except (ValueError,TypeError) as exc:
        raise ValueError(f'{path}: invalid numeric column in {columns}') from exc


def _select_action(rows: Sequence[dict[str,str]], path: Path,
                   source: str='q_gello_velocity', cutoff_hz: float=5.0,
                   limits: Sequence[float] | None=None) -> tuple[np.ndarray,tuple[str,...]]:
    if source not in ACTION_SOURCES:
        raise ValueError(f'action_source must be one of {ACTION_SOURCES}')
    positions_columns=Q_GELLO_COLUMNS if source=='q_gello_velocity' else Q_ROBOT_COLUMNS
    positions=_matrix(rows,positions_columns,path)
    if not np.isfinite(positions).all():
        raise ValueError(f'{path}: non-finite {source} positions; refusing to interpolate')
    times=_matrix(rows,('time',),path).reshape(-1)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError(f'{path}: timestamps must be finite and strictly increasing')
    if not np.isfinite(cutoff_hz) or cutoff_hz<0:
        raise ValueError('action_lowpass_hz must be finite and nonnegative')
    fps=1.0/float(np.median(np.diff(times)))
    action=lowpass_zero_phase(finite_difference(positions,times),cutoff_hz,fps)
    if limits is not None:
        limit=np.asarray(limits,dtype=np.float64)
        if limit.shape!=(DOF,) or not np.isfinite(limit).all() or np.any(limit<=0):
            raise ValueError('action_abs_limits must contain six positive finite values')
        action=np.clip(action,-limit,limit)
    if not np.isfinite(action).all():
        raise ValueError(f'{path}: non-finite action after filtering')
    return action.astype(np.float32),positions_columns


def episode_arrays(episode_dir: Path, *, action_source: str='q_gello_velocity',
                   action_lowpass_hz: float=5.0,
                   action_abs_limits: Sequence[float] | None=None
                   ) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,dict[str,Any]]:
    """Return aligned q_robot, raw F/T, velocity actions, local CSV indices.

    Explicitly read CSV even when legacy NPYs exist, preventing an old
    action.npy (possibly position-valued) from silently overriding labels.
    """
    path=episode_dir/'data.csv'
    rows=_read_csv_rows(path)
    robot=_matrix(rows,Q_ROBOT_COLUMNS,path)
    ft=_matrix(rows,FT_COLUMNS,path)
    action,columns=_select_action(rows,path,action_source,action_lowpass_hz,action_abs_limits)
    valid=np.isfinite(robot).all(axis=1)&np.isfinite(ft).all(axis=1)
    indices=np.flatnonzero(valid).astype(np.int64)
    if len(indices)<3:
        raise ValueError(f'{path}: fewer than 3 jointly finite robot/F-T rows')
    # All actions are differentiated on the complete timeline BEFORE filtering
    # non-finite robot/F-T observations. No time compression occurs.
    return (robot[valid].astype(np.float32),ft[valid].astype(np.float32),action[valid],indices,
            {'source':'data.csv','rows':len(rows),'retained_rows':len(indices),
             'dropped_nonfinite_rows':int((~valid).sum()),
             'action_source':action_source,'action_columns':list(columns),
             'action_units':'rad/s','action_lowpass_hz':action_lowpass_hz})


def action_settings(document: dict[str,Any]) -> tuple[str,float,Sequence[float]|None]:
    dataset=document.get('dataset',{})
    source=str(dataset.get('action_source','q_gello_velocity'))
    cutoff=float(dataset.get('action_lowpass_hz',5.0))
    limits=dataset.get('action_abs_limits')
    return source,cutoff,limits


def validate_dataset(config_path: str, raw_root: str) -> dict[str,Any]:
    document=load_yaml(config_path)
    spec:ForceTorqueSpec=validate_step7_config(document)
    source,cutoff,limits=action_settings(document)
    root=Path(raw_root).expanduser().resolve()
    episodes=sorted(p for p in root.glob('episode_*') if p.is_dir())
    if len(episodes)<2:
        raise ValueError('At least two episodes required')
    reports=[]
    for directory in episodes:
        robot,ft,action,indices,metadata=episode_arrays(directory,action_source=source,
            action_lowpass_hz=cutoff,action_abs_limits=limits)
        calibrated,bias=process_ft(ft,spec)
        state=concatenate_state(robot,calibrated)
        if state.shape!=(len(action),12) or action.shape[1]!=DOF:
            raise ValueError(f'{directory}: invalid aligned dimensions')
        reports.append({'episode':directory.name,'frames':len(state),'state_dim':12,
            'action_dim':6,'first_source_row_index':int(indices[0]),
            'last_source_row_index':int(indices[-1]),'ft_bias':bias.tolist(),
            'ft_calibrated_mean':calibrated.mean(axis=0).tolist(),
            'ft_calibrated_std':calibrated.std(axis=0).tolist(),**metadata})
    return {'raw_root':str(root),'episodes':len(reports),'state_dim':12,'action_dim':6,
            'action_source':source,'action_lowpass_hz':cutoff,
            'normalization':{'offline_standardization_applied':False,
                             'owner':'LeRobot ACT','mode':'MEAN_STD'},'items':reports}


def main(argv: list[str]|None=None)->None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--raw-root',required=True)
    parser.add_argument('--report')
    args=parser.parse_args(argv)
    report=validate_dataset(args.config,args.raw_root)
    text=json.dumps(report,indent=2)
    print(text)
    if args.report:
        path=Path(args.report).expanduser().resolve()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
