#!/usr/bin/env python3
"""Headless full-body UR5e + racket snapshots, including all sampled classes.

The free camera is fitted to the world-space bounding spheres of *visible*
robot geometries for every configuration. No racket-only close-up is generated.
"""
from __future__ import annotations
import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')
import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw

JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
INITIAL = np.array([0., 0., 0., 4.712, -4.722, -1.571])


def get_site_id(model, name):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        raise ValueError(f'Missing site: {name}')
    return sid


def validate_attachment(model, data):
    tcp = get_site_id(model, 'attachment_site')
    origin = data.site_xpos[tcp]
    rotation = data.site_xmat[tcp].reshape(3, 3)
    expected = {
        'racket_attachment': (0., 0., 0.),
        'racket_tip': (0., .215, .05),
        'racket_bottom': (0., -.045, .05),
    }
    for name, offset in expected.items():
        sid = get_site_id(model, name)
        actual = rotation.T @ (data.site_xpos[sid] - origin)
        if not np.allclose(actual, offset, atol=1e-6, rtol=0):
            raise RuntimeError(f'Invalid TCP-to-{name} offset: {actual} vs {offset}')


def visible_geom_ids(model, show_collision):
    groups = (2, 3) if show_collision else (2,)
    ids = np.flatnonzero(np.isin(model.geom_group, groups))
    if not len(ids):
        raise RuntimeError('No visible robot geoms found in groups 2/3')
    # Require both racket and UR5e geometry to be present.
    racket = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'racket')
    if racket < 0 or not np.any(model.geom_bodyid[ids] == racket):
        raise RuntimeError('Racket has no visible geometry in the selected groups')
    if not np.any((model.geom_bodyid[ids] != racket) & (model.geom_bodyid[ids] != 0)):
        raise RuntimeError('UR5e visual geometry is missing')
    return ids


def fitted_camera(model, data, geom_ids, width, height, azimuth, elevation, padding):
    """Fit bounding spheres inside a conservative 40-degree vertical FOV.

    The distance formula bounds the complete model by a sphere and accommodates
    narrow images; this avoids cropping in extreme joint configurations.
    """
    centers = data.geom_xpos[geom_ids]
    radii = np.maximum(model.geom_rbound[geom_ids], 0.)
    if not np.isfinite(centers).all() or not np.isfinite(radii).all():
        raise RuntimeError('Invalid world geometry bounds')
    low = np.min(centers - radii[:, None], axis=0)
    high = np.max(centers + radii[:, None], axis=0)
    center = (low + high) / 2.
    radius = float(np.max(np.linalg.norm(centers - center, axis=1) + radii))
    radius = max(radius, .05)
    vfov = math.radians(40.)
    hfov = 2 * math.atan((width / height) * math.tan(vfov / 2))
    half_fov = min(vfov, hfov) / 2
    distance = max(1.0, padding * radius / math.sin(half_fov))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def render_pose(model, data, renderer, q, qpos_indices, geom_ids, path, title,
                width, height, azimuth, elevation, padding, show_collision):
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint angles')
    data.qpos[qpos_indices] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    camera = fitted_camera(model, data, geom_ids, width, height,
                           azimuth, elevation, padding)
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[2] = 1
    if show_collision:
        options.geomgroup[3] = 1
    renderer.update_scene(data, camera=camera, scene_option=options)
    image = Image.fromarray(renderer.render()).convert('RGB')
    canvas = Image.new('RGB', (image.width, image.height + 58), 'white')
    canvas.paste(image, (0, 58))
    pen = ImageDraw.Draw(canvas)
    color = '#a32626' if title.startswith('DANGEROUS') else '#147345' if title.startswith('SAFE') else '#222222'
    pen.text((12, 7), title, fill=color)
    pen.text((12, 31), 'q [rad]: ' + ', '.join(f'{x:.3f}' for x in q), fill='#222222')
    canvas.save(path)
    print('Saved', path)


def main():
    p = argparse.ArgumentParser(description='Render complete UR5e and green racket')
    p.add_argument('--xml', required=True)
    p.add_argument('--npz', default=None)
    p.add_argument('--out', default='/gello/outputs/offline_safety/rendered_examples')
    p.add_argument('--per-class', type=int, default=3)
    p.add_argument('--width', type=int, default=1000)
    p.add_argument('--height', type=int, default=750)
    p.add_argument('--azimuth', type=float, default=140.)
    p.add_argument('--elevation', type=float, default=-20.)
    p.add_argument('--padding', type=float, default=1.35)
    p.add_argument('--show-collision', action='store_true')
    args = p.parse_args()
    if args.per_class < 1 or min(args.width, args.height) < 1:
        p.error('per-class, width and height must be positive')
    if not np.isfinite([args.azimuth, args.elevation, args.padding]).all() or args.padding < 1.0:
        p.error('camera angles must be finite and padding >= 1')
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(Path(args.xml).expanduser().resolve()))
    if args.width > model.vis.global_.offwidth or args.height > model.vis.global_.offheight:
        p.error('Image dimensions exceed MJCF offscreen framebuffer')
    data = mujoco.MjData(model)
    indices = np.array([model.jnt_qposadr[model.joint(n).id] for n in JOINTS])
    data.qpos[indices] = INITIAL
    mujoco.mj_forward(model, data)
    validate_attachment(model, data)
    geoms = visible_geom_ids(model, args.show_collision)
    manifest = []
    def save(renderer, q, filename, title):
        render_pose(model, data, renderer, q, indices, geoms, out / filename, title,
                    args.width, args.height, args.azimuth, args.elevation,
                    args.padding, args.show_collision)
    with mujoco.Renderer(model, width=args.width, height=args.height) as renderer:
        save(renderer, INITIAL, 'initial_ur5e_racket.png', 'INITIAL UR5e + RACKET')
        if args.npz:
            with np.load(args.npz, allow_pickle=False) as samples:
                q = np.asarray(samples['q'], dtype=float)
                safe = np.asarray(samples['safe'], dtype=bool)
                if q.ndim != 2 or q.shape[1] != 6 or safe.shape != (len(q),):
                    raise ValueError('NPZ q must be (N,6), safe must be (N,)')
                labels = samples['label'] if 'label' in samples.files else None
                for flag, category in ((True, 'SAFE'), (False, 'DANGEROUS')):
                    candidates = np.flatnonzero(safe == flag)
                    if not len(candidates):
                        print('No examples in class', category)
                        continue
                    chosen = candidates[np.linspace(0, len(candidates)-1,
                                         min(args.per_class, len(candidates)), dtype=int)]
                    for number, idx in enumerate(chosen, 1):
                        filename = f'{category.lower()}_{number:02d}.png'
                        save(renderer, q[idx], filename, f'{category} | sample {idx}')
                        manifest.append({'category': category, 'sample_index': int(idx),
                                         'q_rad': q[idx].tolist(), 'image': filename,
                                         'label_bits': int(labels[idx]) if labels is not None else None})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
