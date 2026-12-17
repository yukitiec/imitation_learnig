"""Compare raw cameras and DIS/BGS in a 2x2 video dashboard."""
from __future__ import annotations
import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import yaml
from .optflow import DISConfig, DISProcessor
from .bgs import BGSConfig, BGSProcessor


def read_config(path):
    with Path(path).open(encoding='utf-8') as f:
        dataset = yaml.safe_load(f)['dataset']
    cfg = dataset.get('image_processing', {})
    method = str(cfg.get('method', 'dis')).lower()
    if method not in ('none', 'dis', 'bgs'):
        raise ValueError('image_processing.method must be none, dis, or bgs')
    return dataset, cfg, method


def frames_in(folder):
    paths = sorted(folder.glob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNG images: {folder}')
    return paths


def read_rgb(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unable to read {path}')
    return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def panel(rgb, title):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0,0), (min(bgr.shape[1]-1,430),32), (18,18,18), -1)
    cv2.putText(bgr,title,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    return bgr


def run(root, config_path, output, method_override=None, show=False, max_frames=None):
    dataset, settings, method = read_config(config_path)
    if method_override:
        method = method_override
    size_hw = dataset.get('image_size',[512,512])
    height,width = map(int,size_hw)
    size=(width,height)
    left,right = frames_in(Path(root)/'image1'),frames_in(Path(root)/'image2')
    if len(left) != len(right):
        raise ValueError(f'Camera frame count mismatch: {len(left)} vs {len(right)}')
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError('Camera PNG basenames must match for synchronized comparison')
    fps = float(dataset.get('fps',60))
    dis_cfg = DISConfig.from_mapping(settings.get('dis',{}))
    bgs_cfg = BGSConfig.from_mapping(settings.get('bgs',{}))
    lag = dis_cfg.baseline_frames if method=='dis' else bgs_cfg.baseline_frames if method=='bgs' else 0
    processors = ([DISProcessor(dis_cfg),DISProcessor(dis_cfg)] if method=='dis'
                  else [BGSProcessor(bgs_cfg),BGSProcessor(bgs_cfg)] if method=='bgs' else [])
    histories = [deque(maxlen=lag+1),deque(maxlen=lag+1)]
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width*2,height*2))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot create {output}')
    count=min(len(left),len(right),max_frames if max_frames is not None else len(left))
    processed=0
    started=perf_counter()
    try:
        for i in range(count):
            loop_start=perf_counter()
            current=[read_rgb(left[i],size),read_rgb(right[i],size)]
            results=[]
            for camera in range(2):
                histories[camera].append(current[camera])
                if method=='none':
                    result=current[camera]
                elif len(histories[camera])<lag+1:
                    result=np.zeros_like(current[camera])
                elif method=='dis':
                    result=processors[camera].process(histories[camera][0],current[camera])
                else:
                    result=processors[camera].process(list(histories[camera]))
                results.append(result)
            processed+=1
            elapsed=perf_counter()-started
            avg_fps=processed/max(elapsed,1e-9)
            dashboard=np.vstack((np.hstack((panel(current[0],f'Original image1 | {avg_fps:.1f} fps'),
                                            panel(current[1],'Original image2'))),
                                 np.hstack((panel(results[0],f'{method.upper()} image1'),
                                            panel(results[1],f'{method.upper()} image2')))))
            writer.write(dashboard)
            if show:
                cv2.imshow('Image processing comparison',dashboard)
                if cv2.waitKey(1)&255==27:
                    break
    finally:
        writer.release()
        if show:
            cv2.destroyAllWindows()
    elapsed=perf_counter()-started
    print(f'method={method} frames={processed} throughput_fps={processed/max(elapsed,1e-9):.2f} output={output}')


def main(argv=None):
    parser=argparse.ArgumentParser(description='DIS / BGS comparison dashboard')
    parser.add_argument('--root',required=True,help='Folder containing image1/ and image2/')
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',default='/workspace/outputs/img_process_test.mp4')
    parser.add_argument('--method',choices=('none','dis','bgs'))
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--max-frames',type=int)
    args=parser.parse_args(argv)
    run(args.root,args.config,args.output,args.method,args.show,args.max_frames)

if __name__=='__main__':
    main()
