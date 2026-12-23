"""Offline BALL-ONLY video tracking. Run: python3 -m mpc_pkg.test.test_tracking."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import yaml
from mpc_pkg.ibvs.template_matching import TemplateMatcher

VIDEOS = ('083_cam1.mp4', '083_cam2.mp4', '103_cam1.mp4', '103_cam2.mp4')
FIELDS = ('frame','time_s','object_id','detected','score','x','y','center_x','center_y',
          'width','height','template','search_mode','processing_fps')

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    package = Path(__file__).resolve().parents[2]
    p.add_argument('--config', type=Path, default=package/'config'/'ibvs.yaml')
    p.add_argument('--video-dir', type=Path, default=package/'video')
    p.add_argument('--output', type=Path, default=package/'outputs'/'ibvs_tracking')
    p.add_argument('--videos', nargs='*', default=list(VIDEOS))
    p.add_argument('--max-frames', type=int, default=0)
    args = p.parse_args(argv)
    if args.max_frames < 0: p.error('--max-frames must be >= 0')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8')) or {}
    settings = cfg.get('template_matching', cfg)
    root = Path(settings.get('template_root', package/'mpc_pkg'/'ibvs'/'template')).expanduser()
    if not root.is_absolute(): root = (args.config.resolve().parent/root).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries=[]
    for name in args.videos:
        path=args.video_dir/name
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f'[WARN] Cannot open {path}')
            continue
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps<=0:fps=30.0
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width<=0 or height<=0:
            cap.release();print(f'[WARN] Invalid video dimensions: {path}');continue
        # Load ONLY ball templates. Racket tracking is fully disabled.
        matcher=TemplateMatcher(root,float(settings.get('theta_zncc',.7)),
            settings.get('mode_detection','ROI_BASED'),float(settings.get('scale_search',3.)),
            bool(settings.get('use_cropped',True)),
            greedy=bool(settings.get('greedy',True)),
            verify_interval=int(settings.get('verify_interval',15)),
            max_center_jump_factor=float(settings.get('max_center_jump_factor',2.)),
            min_score_margin=float(settings.get('min_score_margin',0.)),
            objects=('ball',))
        folder=args.output/Path(name).stem
        folder.mkdir(parents=True,exist_ok=True)
        writer=cv2.VideoWriter(str(folder/'tracking_overlay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        if not writer.isOpened():
            cap.release();raise RuntimeError(f'Cannot create output MP4: {folder}')
        rows=[];durations=[];frame_idx=0
        try:
            while args.max_frames==0 or frame_idx<args.max_frames:
                ok,frame=cap.read()
                if not ok:break
                t0=perf_counter()
                det=matcher.detect(frame,'ball')
                dt=max(perf_counter()-t0,1e-9)
                durations.append(dt)
                rate=1/dt
                found=bool(det.found)
                nan=float('nan')
                x=float(det.x) if found else nan
                y=float(det.y) if found else nan
                bw=float(det.width) if found else nan
                bh=float(det.height) if found else nan
                rows.append(dict(frame=frame_idx,time_s=frame_idx/fps,object_id='ball',
                    detected=int(found),score=float(det.score),x=x,y=y,
                    center_x=x+bw/2 if found else nan,
                    center_y=y+bh/2 if found else nan,
                    width=bw,height=bh,template=det.template if found else '',
                    search_mode=det.search_mode,processing_fps=rate))
                if found:
                    a=(round(x),round(y));b=(round(x+bw),round(y+bh))
                    cv2.rectangle(frame,a,b,(0,220,0),2)
                    cv2.circle(frame,(round(x+bw/2),round(y+bh/2)),3,(0,0,255),-1)
                    cv2.putText(frame,f'ball | {det.template} | ZNCC {det.score:.3f}',
                        (a[0],max(20,a[1]-7)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),2)
                else:
                    cv2.putText(frame,'ball: LOST',(10,55),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                cv2.putText(frame,f'Matching: {rate:.1f} FPS | Video: {fps:.1f} FPS',
                    (10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
                writer.write(frame)
                frame_idx+=1
        finally:
            writer.release();cap.release()
        if not rows:
            print(f'[WARN] No frames decoded: {path}')
            continue
        with (folder/'tracking.csv').open('w',newline='',encoding='utf-8') as f:
            out=csv.DictWriter(f,fieldnames=FIELDS)
            out.writeheader();out.writerows(rows)
        for field,ylabel in [('x','Bounding-box x (px)'),('y','Bounding-box y (px)'),
                              ('center_x','Ball center x (px)'),('center_y','Ball center y (px)'),
                              ('width','Bounding-box width (px)'),('height','Bounding-box height (px)')]:
            fig,ax=plt.subplots(figsize=(10,4))
            ax.plot([r['time_s'] for r in rows],[r[field] for r in rows],label='ball',linewidth=1)
            ax.set(xlabel='Time (s)',ylabel=ylabel,title=f'{Path(name).stem}: ball {field}')
            ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
            fig.savefig(folder/f'{field}_vs_time.png',dpi=160)
            plt.close(fig)
        summary=dict(video=name,frames=len(rows),video_fps=fps,
                     ball_detected=sum(r['detected'] for r in rows),
                     ball_detection_rate=sum(r['detected'] for r in rows)/len(rows),
                     mean_processing_fps=len(durations)/sum(durations),
                     racket_tracking='disabled')
        summaries.append(summary)
        print(f'[OK] {name}: {len(rows)} frames; ball detected {summary["ball_detection_rate"]:.1%}; {folder}')
    (args.output/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    return 0 if summaries else 2

if __name__=='__main__':
    raise SystemExit(main())
