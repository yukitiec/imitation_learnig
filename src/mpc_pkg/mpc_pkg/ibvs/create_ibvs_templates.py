"""Interactive Step 1 IBVS template cropper for ball and racket PNG sources.

Run on a machine/container with a graphical desktop and OpenCV HighGUI.
The source directories are scanned non-recursively. Original images are never changed.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'template',
                   help='Directory containing ball/ and racket/ source PNG files')
    p.add_argument('--output', type=Path, default=None,
                   help='Output root; defaults to <root>/cropped')
    p.add_argument('--objects', nargs='+', choices=('ball', 'racket'), default=['ball', 'racket'])
    p.add_argument('--min-size', type=int, default=8)
    p.add_argument('--display-max-width', type=int, default=1280)
    p.add_argument('--display-max-height', type=int, default=900)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def main():
    a = arguments()
    if a.min_size < 1 or min(a.display_max_width, a.display_max_height) < 1:
        raise SystemExit('Invalid dimensions')
    if not os.environ.get('DISPLAY') and os.name != 'nt':
        raise SystemExit('OpenCV selectROI requires a GUI DISPLAY. Launch the runtime container with --gui and MUJOCO_GL=glfw, or run on the host.')
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit('Install python3-opencv (with HighGUI support) to use selectROI') from exc
    root = a.root.expanduser().resolve()
    output = (a.output or root / 'cropped').expanduser().resolve()
    if output == root or output in (root / 'ball', root / 'racket'):
        raise SystemExit('Output must not replace the source directories')
    manifest = []
    try:
        for label in a.objects:
            source_dir = root / label
            if not source_dir.is_dir():
                print(f'[WARN] Missing directory: {source_dir}')
                continue
            files = sorted(x for x in source_dir.glob('*.png') if x.is_file())
            if not files:
                print(f'[WARN] No PNGs in {source_dir}')
                continue
            dest = output / label
            dest.mkdir(parents=True, exist_ok=True)
            for index, src in enumerate(files, 1):
                img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
                if img is None:
                    print(f'[SKIP] Unreadable: {src}')
                    continue
                h, w = img.shape[:2]
                scale = min(1., a.display_max_width / w, a.display_max_height / h)
                dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
                view = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
                # selectROI accepts grayscale/BGR/BGRA images, but BGRA display
                # varies by OpenCV backend. Normalize the preview to BGR.
                if view.ndim == 2:
                    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
                elif view.shape[2] == 4:
                    view = cv2.cvtColor(view, cv2.COLOR_BGRA2BGR)
                title = f'IBVS Step 1 [{label} {index}/{len(files)}] {src.name} | ENTER accept / C cancel'
                print(f'[{label} {index}/{len(files)}] {src.name}: drag a rectangle, ENTER/SPACE to accept; C to skip')
                try:
                    x, y, rw, rh = map(int, cv2.selectROI(title, view, showCrosshair=True, fromCenter=False))
                finally:
                    cv2.destroyWindow(title)
                if rw <= 0 or rh <= 0:
                    print('  skipped')
                    continue
                # Map display rectangle back to original pixel coordinates.
                x0 = max(0, min(w - 1, int(x / scale)))
                y0 = max(0, min(h - 1, int(y / scale)))
                x1 = min(w, max(x0 + 1, int(round((x + rw) / scale))))
                y1 = min(h, max(y0 + 1, int(round((y + rh) / scale))))
                if x1 - x0 < a.min_size or y1 - y0 < a.min_size:
                    print(f'  skipped: crop smaller than {a.min_size}px')
                    continue
                crop = img[y0:y1, x0:x1].copy()
                dst = dest / f'{src.stem}_template.png'
                if dst.exists() and not a.overwrite:
                    suffix = 2
                    while (dest / f'{src.stem}_template_{suffix:02d}.png').exists():
                        suffix += 1
                    dst = dest / f'{src.stem}_template_{suffix:02d}.png'
                if not cv2.imwrite(str(dst), crop):
                    raise OSError(f'Failed to write {dst}')
                manifest.append(dict(object=label, source=str(src), template=str(dst),
                                     x=x0, y=y0, width=x1-x0, height=y1-y0,
                                     original_width=w, original_height=h,
                                     created_utc=datetime.now(timezone.utc).isoformat()))
                print(f'  saved {dst} ({x1-x0}x{y1-y0})')
    finally:
        cv2.destroyAllWindows()
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'crop_manifest.csv').open('w', newline='', encoding='utf-8') as f:
            fields = ['object','source','template','x','y','width','height','original_width','original_height','created_utc']
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(manifest)
        (output / 'crop_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Done: {len(manifest)} crops saved under {output}')


if __name__ == '__main__':
    main()
