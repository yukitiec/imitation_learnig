"""Offline UR5e/racket joint-velocity MPC with MuJoCo collision validation.

An unsafe initial configuration is a geometric condition, not a Python error.
Default behavior: report unsafe initial state and search for an independent safe
simulation start. --strict-start stops instead; never commands hardware.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import inspect
from pathlib import Path
from time import perf_counter_ns

import casadi as ca
import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from mpc_pkg.safety.model import Robot
try:
    from mpc_pkg.safety.runtime_collision_checker import RuntimeCollisionChecker
except ImportError:
    from mpc_pkg.safety.runtime_collision import RuntimeCollisionChecker

NAMES = ('lower', 'upper', 'self', 'obstacle')
REFACTOR_VERSION = 'step2-braking-aware-v5'



def get_pose(robot, q):
    robot.set_q(q)
    return (robot.data.site_xpos[robot.tcp].copy(),
            Rotation.from_matrix(robot.data.site_xmat[robot.tcp].reshape(3, 3)).as_quat())


def get_jacobian(robot, q):
    robot.set_q(q)
    jp = np.zeros((3, robot.model.nv))
    jr = np.zeros_like(jp)
    mujoco.mj_jacSite(robot.model, robot.data, jp, jr, robot.tcp)
    return jp[:, robot.dadr].copy(), jr[:, robot.dadr].copy()


def query(checker, q):
    r = checker.check(q)
    d = np.array([r.lower_clearance, r.upper_clearance,
                  r.self_distance, r.obstacle_distance], dtype=float)
    if np.isnan(d).any():
        raise RuntimeError('MuJoCo returned NaN clearance')
    return d, r


def margins(checker, cfg):
    minimum = float(cfg['minimum_distance_m'])
    return np.array([minimum, minimum, max(minimum, checker.margin),
                     max(minimum, checker.obstacle_margin)])


def violations(d, required, tolerance=1e-8):
    return [name for name, value, bound in zip(NAMES, d, required)
            if value < bound - tolerance]


def safe_query(checker, q, required):
    d, r = query(checker, q)
    return not violations(d, required) and r.safe, d, r


def distance_gradient(checker, q, epsilon=1e-5):
    base, _ = query(checker, q)
    gradients = np.zeros((4, 6))
    for j in range(6):
        plus = q.copy(); minus = q.copy()
        plus[j] = min(checker.robot.upper[j], q[j] + epsilon)
        minus[j] = max(checker.robot.lower[j], q[j] - epsilon)
        if plus[j] <= minus[j]:
            continue
        dp, _ = query(checker, plus)
        dm, _ = query(checker, minus)
        valid = np.isfinite(base) & np.isfinite(dp) & np.isfinite(dm)
        gradients[valid, j] = (dp[valid] - dm[valid]) / (plus[j] - minus[j])
    return base, gradients


def rotation_error(target, actual):
    return (Rotation.from_quat(target) * Rotation.from_quat(actual).inv()).as_rotvec()


def rectangle_reference(q_initial, robot, seconds, dt, cfg):
    _, initial_quat = get_pose(robot, q_initial)
    x0, x1 = [float(x) for x in cfg['rectangle_x_m']]
    z0, z1 = [float(x) for x in cfg['rectangle_z_m']]
    y = float(cfg.get('rectangle_y_m', 0.0))
    corners = np.array([[x0,y,z0], [x1,y,z0], [x1,y,z1],
                        [x0,y,z1], [x0,y,z0]], dtype=float)
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    count = max(1, int(np.ceil(seconds / dt)))
    ts = np.arange(count+1)*dt
    progress = np.minimum(ts/seconds, 1.)*cumulative[-1]
    xyz = np.stack([np.interp(progress, cumulative, corners[:, i]) for i in range(3)], axis=1)
    axis = np.asarray(cfg.get('orientation_offset_axis', [0,0,1]), dtype=float)
    if axis.shape != (3,) or np.linalg.norm(axis) < 1e-12:
        raise ValueError('orientation_offset_axis must be nonzero 3-vector')
    quat = (Rotation.from_quat(initial_quat) * Rotation.from_rotvec(
        axis/np.linalg.norm(axis)*float(cfg.get('orientation_offset_rad', 0.1)))).as_quat()
    return ts, xyz, np.tile(quat, (len(ts),1))


def find_safe_start(robot, checker, requested, required, attempts, seed):
    """Deterministic bounded search. Never claim a safe transition from requested q."""
    rng = np.random.default_rng(seed)
    candidates = [np.clip(np.zeros(6), robot.lower, robot.upper)]
    # Broader uniform joint-space coverage supplements local perturbations.
    for _ in range(max(1, attempts//3)):
        candidates.append(rng.uniform(robot.lower, robot.upper))
    for scale in (0.1, 0.3, 0.6, 1.0):
        for _ in range(max(1, attempts//4)):
            candidates.append(np.clip(requested + rng.normal(0, scale, 6), robot.lower, robot.upper))
    candidates = candidates[:attempts]
    for i, candidate in enumerate(candidates):
        safe, d, _ = safe_query(checker, candidate, required)
        if safe:
            return candidate, i, d
    return None, len(candidates), None


def braking_diagnostics(checker, q, velocity, required, dt, amax, fractions=(0., .25, .5, .75, 1.)):
    """Sample the actual rate-limited braking step and name its first violation."""
    u = np.sign(velocity)*np.maximum(np.abs(velocity)-amax*dt, 0.)
    checks = []
    for f in fractions:
        test = q + f*dt*u
        distances, result = query(checker, test)
        failures = violations(distances, required)
        if np.any(test < checker.robot.lower-1e-9) or np.any(test > checker.robot.upper+1e-9):
            failures.append('joint_limits')
        if not result.safe and not failures:
            failures.append('checker_unsafe')
        checks.append({'fraction':float(f), 'q_rad':test.tolist(),
                       'clearances_m':dict(zip(NAMES, finite_json(distances))),
                       'violations':failures})
    return u, checks


class LinearizedMPC:
    def __init__(self, robot, checker, cfg):
        self.robot, self.checker, self.cfg = robot, checker, cfg
        self.dt = 1.0/float(cfg['control_rate_hz'])
        self.N = int(cfg['predictive_horizon'])
        self.vmax = np.asarray(cfg['maximum_joint_velocity'], dtype=float)
        self.amax = np.asarray(cfg['maximum_joint_acceleration'], dtype=float)
        self.required = margins(checker, cfg)
        self.activation = float(cfg['activation_distance_m'])
        self.trust = float(cfg.get('trust_region_rad', 0.035))
        self.last_plan = None
        self.last_diagnostic = {}
        self.brake_factor = float(cfg.get('braking_deceleration_factor', 0.25))
        self.brake_buffer = float(cfg.get('braking_buffer_m', 0.001))
        self.max_horizon = int(cfg.get('maximum_predictive_horizon', 12))
        self.N = min(self.max_horizon, max(self.N, int(np.ceil(float(cfg.get('braking_horizon_s', 0.06))/self.dt))))
        if not (0 < self.brake_factor <= 1 and self.brake_buffer >= 0 and self.max_horizon >= 1):
            raise ValueError('Invalid braking parameters')
        self.flat_gradient_tol = float(cfg.get('clearance_gradient_tolerance', 1e-10))
        self.constraint_tolerance = float(cfg.get('clearance_constraint_tolerance_m', 1e-8))
        if (self.flat_gradient_tol < 0 or self.constraint_tolerance < 0):
            raise ValueError('Clearance tolerances must be nonnegative')
        if (self.dt <= 0 or self.N < 1 or self.trust <= 0 or
            self.vmax.shape != (6,) or self.amax.shape != (6,) or
            np.any(self.vmax <= 0) or np.any(self.amax <= 0) or
            self.activation <= max(self.required)):
            raise ValueError('Invalid horizon, control limits, trust region, or activation distance')

    def _solve_once(self, q0, u_prev, xyz, quats, *, cold=False, trust_scale=1.0):
        begin = perf_counter_ns()
        N, dt = self.N, self.dt
        if cold or self.last_plan is None:
            nominal = np.tile(q0, (N+1, 1))
        else:
            nominal = np.vstack((q0, self.last_plan[2:], self.last_plan[-1]))
        opti = ca.Opti()
        Q = opti.variable(6, N+1)
        U = opti.variable(6, N)
        opti.subject_to(Q[:, 0] == ca.DM(q0))
        objective = 0
        for k in range(N):
            opti.subject_to(Q[:, k+1] == Q[:, k] + dt*U[:, k])
            opti.subject_to(opti.bounded(-self.vmax, U[:, k], self.vmax))
            previous = ca.DM(u_prev) if k == 0 else U[:, k-1]
            opti.subject_to(opti.bounded(-self.amax*dt, U[:, k]-previous, self.amax*dt))
            opti.subject_to(opti.bounded(self.robot.lower, Q[:, k+1], self.robot.upper))
            qbar = np.clip(nominal[k+1], self.robot.lower, self.robot.upper)
            opti.subject_to(opti.bounded(np.maximum(self.robot.lower, qbar-self.trust*trust_scale),
                                         Q[:, k+1], np.minimum(self.robot.upper, qbar+self.trust*trust_scale)))
            pbar, rbar = get_pose(self.robot, qbar)
            jp, jr = get_jacobian(self.robot, qbar)
            delta = Q[:, k+1] - ca.DM(qbar)
            position_error = ca.DM(pbar-xyz[k+1]) + ca.DM(jp)@delta
            orientation_err = ca.DM(rotation_error(quats[k+1], rbar)) - ca.DM(jr)@delta
            objective += (float(self.cfg['w_pos'])*ca.sumsqr(position_error)
                          + float(self.cfg['w_ori'])*ca.sumsqr(orientation_err)
                          + float(self.cfg['w_u'])*ca.sumsqr(U[:, k])
                          + float(self.cfg['w_a'])*ca.sumsqr((U[:, k]-previous)/dt))
            dbar, gradient = distance_gradient(self.checker, qbar)
            # Include all finite violated and near-active distances, even if far
            # outside the safe set. No silent removal of unsafe constraints.
            for j in range(4):
                if not np.isfinite(dbar[j]):
                    continue  # No active obstacle pair, for example: +inf.
                if dbar[j] >= max(self.activation, self.required[j]):
                    continue
                gj = gradient[j]
                # CasADi Opti forbids constant constraints. A zero clearance
                # gradient is common for an inactive joint or a locally flat
                # closest-pair distance. Do NOT replace an unsafe constraint
                # with a tautology or silently weaken its required margin.
                if np.max(np.abs(gj)) <= self.flat_gradient_tol:
                    if dbar[j] < self.required[j] - self.constraint_tolerance:
                        self.last_plan = None
                        return (np.zeros(6),
                                f'flat_unsafe_clearance:{NAMES[j]}:{dbar[j]:.6g}',
                                (perf_counter_ns()-begin)/1e6)
                    # Numerically constant AND already feasible: no symbolic
                    # restriction can be obtained from this linearization.
                    # Exact MuJoCo samples below still check every candidate.
                    continue
                expression = dbar[j] + ca.mtimes(ca.DM(gj.reshape(1, 6)), delta)
                # The numerical gradient guard above is necessary but not
                # sufficient: test the actual CasADi symbolic expression too.
                # Never pass a constant Boolean to Opti.subject_to().
                if expression.is_constant():
                    if dbar[j] < self.required[j] - self.constraint_tolerance:
                        self.last_plan = None
                        return (np.zeros(6),
                                f'constant_unsafe_clearance:{NAMES[j]}:{dbar[j]:.6g}',
                                (perf_counter_ns()-begin)/1e6)
                    continue
                constraint = expression - float(self.required[j])
                if constraint.is_constant():
                    if dbar[j] < self.required[j] - self.constraint_tolerance:
                        self.last_plan = None
                        return (np.zeros(6),
                                f'constant_unsafe_clearance:{NAMES[j]}:{dbar[j]:.6g}',
                                (perf_counter_ns()-begin)/1e6)
                    continue
                opti.subject_to(constraint >= 0)
                # Conservative first-order stopping-distance buffer. This is
                # a heuristic constraint, not a formal viability certificate.
                # Directional acceleration is projected from joint limits;
                # factor < 1 reduces optimism about achievable deceleration.
                effective_a = self.brake_factor * float(np.dot(np.abs(gj), self.amax))
                if effective_a > 1e-9:
                    approach_rate = ca.mtimes(ca.DM(gj.reshape(1, 6)), U[:, k])
                    approaching = ca.fmax(0, -approach_rate)
                    stopping = approaching**2 / (2*effective_a)
                    opti.subject_to(constraint >= stopping + self.brake_buffer)
        opti.minimize(objective)
        opti.solver('ipopt', {'print_time': False},
                    {'print_level': 0, 'max_iter': 80, 'tol': 1e-5, 'sb': 'yes'})
        opti.set_initial(Q, nominal.T)
        opti.set_initial(U, np.tile(np.asarray(u_prev).reshape(6, 1), (1, N)))
        try:
            sol = opti.solve()
            plan = np.asarray(sol.value(Q), dtype=float).reshape((6,N+1)).T
            controls = np.asarray(sol.value(U), dtype=float).reshape((6,N)).T
            status = 'solved'
        except (RuntimeError, ValueError) as exc:
            details = str(exc)
            try:
                solver_status = str(opti.stats().get('return_status', 'unknown'))
            except Exception:
                solver_status = 'unavailable'
            self.last_diagnostic = {
                'solver_status': solver_status,
                'exception': details[:3000],
                'cold_start': bool(cold), 'trust_scale': float(trust_scale),
                'q0_rad': np.asarray(q0).tolist(),
                'previous_velocity_rad_s': np.asarray(u_prev).tolist(),
                'reference_first_xyz_m': np.asarray(xyz[0]).tolist(),
            }
            self.last_plan = None
            return np.zeros(6), 'solver_failed:' + solver_status, (perf_counter_ns()-begin)/1e6
        if not np.isfinite(plan).all() or not np.isfinite(controls).all():
            self.last_plan = None
            return np.zeros(6), 'nonfinite_optimizer_solution', (perf_counter_ns()-begin)/1e6
        # Validate the initial state, predicted nodes and interpolated samples.
        for k in range(N):
            for fraction in (0., 0.25, 0.5, 0.75, 1.):
                test_q = plan[k] + fraction*(plan[k+1]-plan[k])
                if not safe_query(self.checker, test_q, self.required)[0]:
                    self.last_plan = None
                    return np.zeros(6), 'exact_collision_rejection', (perf_counter_ns()-begin)/1e6
        # Recheck the *executed* first command at intermediate substeps.
        # This does not establish continuous-time collision freedom.
        for fraction in (0.25, 0.5, 0.75, 1.0):
            actual_next = q0 + fraction*dt*controls[0]
            if not safe_query(self.checker, actual_next, self.required)[0]:
                self.last_plan = None
                return np.zeros(6), 'executed_step_collision_rejection', (perf_counter_ns()-begin)/1e6
        brake_u, brake_checks = braking_diagnostics(self.checker,
            q0 + dt*controls[0], controls[0], self.required, dt, self.amax)
        if any(c['violations'] for c in brake_checks):
            self.last_plan = None
            self.last_diagnostic = {'braking_viability_checks':brake_checks,
                                    'candidate_velocity_rad_s':controls[0].tolist()}
            return np.zeros(6), 'braking_viability_rejection', (perf_counter_ns()-begin)/1e6
        self.last_plan = plan
        return controls[0], status, (perf_counter_ns()-begin)/1e6


    def solve(self, q0, u_prev, xyz, quats):
        """Retry a failed local NLP, then apply only checked braking offline."""
        total_ms = 0.0
        errors = []
        for cold, scale in ((False, 1.0), (True, 1.0), (True, 2.0)):
            u, status, ms = self._solve_once(q0, u_prev, xyz, quats,
                                             cold=cold, trust_scale=scale)
            total_ms += ms
            if status == 'solved':
                self.last_diagnostic = {'solver_status': 'solved',
                                        'retry_cold': cold, 'trust_scale': scale}
                return u, status, total_ms
            errors.append({'status': status, 'details': dict(self.last_diagnostic)})
            # No retries for a genuine unsafe clearance or exact collision.
            if not status.startswith('solver_failed:'):
                self.last_diagnostic = {'failures': errors}
                return np.zeros(6), status, total_ms
        # A failed optimization is NOT permission to command arbitrary zero
        # velocity: acceleration constraints may prohibit instant stopping.
        # Try a rate-limited deceleration, and validate all intermediate states.
        braking = np.sign(u_prev)*np.maximum(np.abs(u_prev)-self.amax*self.dt, 0.)
        braking = np.clip(braking, -self.vmax, self.vmax)
        braking, checks = braking_diagnostics(self.checker, np.asarray(q0),
            np.asarray(u_prev), self.required, self.dt, self.amax)
        valid = not any(item['violations'] for item in checks)
        self.last_diagnostic = {'failures': errors, 'braking_rad_s': braking.tolist(),
                                'braking_valid': bool(valid), 'braking_checks':checks,
                                'first_violation':next((c for c in checks if c['violations']), None)}
        if valid:
            self.last_plan = None
            return braking, 'fallback_braking', total_ms
        return np.zeros(6), 'unsafe_no_feasible_braking', total_ms


def geom_info(model, geom_id):
    if geom_id < 0:
        return None
    body_id = int(model.geom_bodyid[geom_id])
    return {'geom_id': int(geom_id),
            'geom_name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)),
            'body_id': body_id,
            'body_name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)}


def closest_pair_report(robot, pair):
    return [geom_info(robot.model, int(gid)) for gid in pair]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))


def finite_json(values):
    return [float(v) if np.isfinite(v) else None for v in values]




def render_initial_pose(robot, q, out, width=1000, height=750,
                        show_collision=True, padding=1.4):
    """Save full-body initial snapshots regardless of safety status.

    The same initial q is used for the visual and collision-geometry views.
    Rendering never changes safety classification or authorizes movement.
    """
    from PIL import Image, ImageDraw
    model, data = robot.model, robot.data
    if width < 1 or height < 1 or padding < 1:
        raise ValueError('Invalid initial rendering dimensions or padding')
    if width > model.vis.global_.offwidth or height > model.vis.global_.offheight:
        raise ValueError('Requested render exceeds model offscreen framebuffer')
    robot.set_q(q)
    visible = np.flatnonzero(model.geom_group == 2)
    if not len(visible):
        raise RuntimeError('No UR5e visual geometries in group 2')
    racket_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'racket')
    if racket_id < 0 or not np.any(model.geom_bodyid[visible] == racket_id):
        raise RuntimeError('Racket visual geometries missing')
    ids = np.flatnonzero(np.isin(model.geom_group, [2, 3]))
    centers = data.geom_xpos[ids]
    radii = np.maximum(model.geom_rbound[ids], 0.)
    low = np.min(centers-radii[:, None], axis=0)
    high = np.max(centers+radii[:, None], axis=0)
    center = (low+high)/2
    radius = max(0.05, float(np.max(np.linalg.norm(centers-center, axis=1)+radii)))
    vfov = math.radians(40)
    hfov = 2*math.atan(width/height*math.tan(vfov/2))
    distance = max(1., padding*radius/math.sin(min(vfov, hfov)/2))
    manifest = []
    views = [('front', 90., -15.), ('oblique', 140., -20.),
             ('side', 180., -10.), ('top', 140., -65.)]
    options = mujoco.MjvOption()
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        for name, azimuth, elevation in views:
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = center
            camera.distance = distance
            camera.azimuth, camera.elevation = azimuth, elevation
            for mode in (['visual', 'collision'] if show_collision else ['visual']):
                options.geomgroup[:] = 0
                options.geomgroup[2 if mode == 'visual' else 3] = 1
                renderer.update_scene(data, camera=camera, scene_option=options)
                image = Image.fromarray(renderer.render()).convert('RGB')
                canvas = Image.new('RGB', (width, height+58), 'white')
                canvas.paste(image, (0, 58))
                pen = ImageDraw.Draw(canvas)
                pen.text((12, 7), f'INITIAL UR5e + RACKET | {name} | {mode}', fill='#222222')
                pen.text((12, 31), 'q [rad]: '+', '.join(f'{v:.3f}' for v in q), fill='#222222')
                filename = f'initial_{name}_{mode}.png'
                canvas.save(out/filename)
                manifest.append({'file': filename, 'view': name, 'mode': mode})
    write_json(out/'initial_render_manifest.json', manifest)
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--render-initial', action='store_true',
                        help='Render the requested initial q even when unsafe')
    parser.add_argument('--render-only', action='store_true',
                        help='Render initial q and diagnostics without running MPC')
    parser.add_argument('--render-width', type=int, default=1000)
    parser.add_argument('--render-height', type=int, default=750)
    parser.add_argument('--no-collision-views', action='store_true')
    parser.add_argument('--strict-start', action='store_true',
                        help='Do not search for a different safe offline starting configuration')
    parser.add_argument('--diagnose-only', action='store_true',
                        help='Write collision pair diagnostics without attempting MPC')
    parser.add_argument('--search-samples', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(f'Step2 implementation: {REFACTOR_VERSION} | {Path(__file__).resolve()}')
    print(f'Runtime collision checker: {inspect.getfile(RuntimeCollisionChecker)}')
    if args.seconds <= 0 or args.search_samples < 1:
        parser.error('seconds and search-samples must be positive')
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or any(key not in cfg for key in ('robot','collision','environment','mpc')):
        raise ValueError('Config must include robot, collision, environment, and mpc mappings')
    mc = cfg['mpc']
    if mc.get('mode_controller') != 'imitation':
        raise ValueError('Only offline imitation reference mode is supported')
    out = Path(args.output).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot(cfg)
    checker = RuntimeCollisionChecker(robot, cfg)
    controller = LinearizedMPC(robot, checker, mc)
    q = np.asarray(mc['initial_joint_rad'], dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError('initial_joint_rad must contain six finite values')
    is_safe, d0, result = safe_query(checker, q, controller.required)
    initial_report = {
        'requested_initial_joint_rad': q.tolist(),
        'clearances_m': dict(zip(NAMES, finite_json(d0))),
        'required_clearances_m': dict(zip(NAMES, controller.required.tolist())),
        'violations': violations(d0, controller.required),
        'closest_self_pair_ids': list(result.closest_self_pair),
        'closest_self_pair': closest_pair_report(robot, result.closest_self_pair),
        'closest_obstacle_pair_ids': list(result.closest_obstacle_pair),
        'closest_obstacle_pair': closest_pair_report(robot, result.closest_obstacle_pair),
        'checker_label': int(result.label), 'safe': bool(is_safe),
        'note': 'No motion from unsafe initial state is authorized.'}
    write_json(out/'initial_safety.json', initial_report)
    if args.render_initial or args.render_only or args.diagnose_only:
        try:
            images = render_initial_pose(robot, q, out, args.render_width,
                                         args.render_height, not args.no_collision_views)
            print('Initial snapshots:', [x['file'] for x in images])
        except Exception as exc:
            # Safety diagnostics must remain available even if GL/codec fails.
            write_json(out/'initial_render_error.json', {'error': str(exc)})
            print('Initial rendering failed:', exc)
            if args.render_only:
                return 5
    if args.render_only:
        print(json.dumps(initial_report, indent=2))
        write_json(out/'summary.json', {'status':'render_only', 'steps':0})
        return 0
    if args.diagnose_only:
        print(json.dumps(initial_report, indent=2))
        write_json(out/'summary.json', {'status':'diagnose_only', 'steps':0})
        return 0
    if not is_safe:
        print('Unsafe initial joint configuration:', json.dumps(initial_report, indent=2))
        if args.strict_start:
            write_json(out/'summary.json', {'status':'unsafe_initial_state', 'steps':0,
                                             'initial_safety':'initial_safety.json'})
            return 2
        alternate, tries, alt_dist = find_safe_start(robot, checker, q, controller.required,
                                                      args.search_samples, args.seed)
        if alternate is None:
            write_json(out/'summary.json', {'status':'no_safe_start_found', 'steps':0,
                                             'search_samples':tries})
            return 3
        q = alternate
        write_json(out/'safe_start.json', {'selected_joint_rad':q.tolist(),
                   'clearances_m':dict(zip(NAMES,finite_json(alt_dist))),
                   'search_samples':tries+1,
                   'note':'Independent simulation start. No collision-free connection to original pose established.'})
        print('Using independently found safe simulation start:', q)
    times, xyz, quats = rectangle_reference(q, robot, args.seconds, controller.dt, mc)
    start_tcp, start_quat = get_pose(robot, q)
    target_start = xyz[0].copy()
    approach_distance = float(np.linalg.norm(target_start-start_tcp))
    approach_speed = float(mc.get('approach_speed_m_s', 0.05))
    if approach_speed <= 0:
        raise ValueError('approach_speed_m_s must be positive')
    approach_steps = int(np.ceil(approach_distance/(approach_speed*controller.dt))) if approach_distance > float(mc.get('approach_tolerance_m', 0.01)) else 0
    if approach_steps > int(mc.get('maximum_approach_steps', 5000)):
        raise ValueError('Approach duration exceeds maximum_approach_steps')
    if approach_steps:
        # Smooth reference interpolation. Robot movement is NOT assumed safe;
        # all actual commands still require MuJoCo collision validation.
        approach_t = np.linspace(0, 1, approach_steps+1)
        blend = 3*approach_t**2-2*approach_t**3
        approach_xyz = start_tcp[None,:] + blend[:,None]*(target_start-start_tcp)[None,:]
        approach_quat = np.tile(start_quat, (approach_steps+1, 1))
        xyz = np.vstack((approach_xyz[:-1], xyz))
        quats = np.vstack((approach_quat[:-1], quats))
        times = np.arange(len(xyz))*controller.dt
    write_json(out/'reference_diagnostic.json', {
        'initial_tcp_xyz_m':start_tcp.tolist(), 'first_rectangle_xyz_m':target_start.tolist(),
        'initial_reference_error_m':approach_distance, 'approach_steps':approach_steps,
        'approach_speed_m_s':approach_speed, 'rectangle_z_m':mc['rectangle_z_m'],
        'effective_horizon_steps':controller.N})
    video = None
    renderer = None
    if args.video:
        import imageio.v2 as imageio
        renderer = mujoco.Renderer(robot.model, width=640, height=480)
        video = imageio.get_writer(str(out/'tracking.mp4'), fps=25, codec='libx264')
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [0.,0.,0.35]
        camera.distance = 2.0
        camera.azimuth = 135.
        camera.elevation = -20.
    rows = []
    previous = np.zeros(6)
    stride = max(1, round(1/(25*controller.dt)))
    try:
        for i, t in enumerate(times[:-1]):
            p, r = get_pose(robot, q)
            d, cr = query(checker, q)
            end = i+controller.N+1
            idx = np.minimum(np.arange(i, end), len(xyz)-1)
            u, status, ms = controller.solve(q, previous, xyz[idx], quats[idx])
            row = {'time_s':float(t), 'status':status, 'solver_ms':ms,
                   'pos_error_m':float(np.linalg.norm(p-xyz[i])),
                   'orientation_error_rad':float(np.linalg.norm(rotation_error(quats[i],r))),
                   'lower_clearance_m':float(d[0]),'upper_clearance_m':float(d[1]),
                   'self_distance_m':float(d[2]),
                   'obstacle_distance_m':float(d[3]),
                   'checker_label':int(cr.label)}
            row.update({f'q{j+1}_rad':float(q[j]) for j in range(6)})
            row.update({f'u{j+1}_rad_s':float(u[j]) for j in range(6)})
            rows.append(row)
            if renderer is not None and i % stride == 0:
                robot.set_q(q)
                renderer.update_scene(robot.data, camera=camera)
                video.append_data(renderer.render())
            if status not in ('solved', 'fallback_braking'):
                write_json(out/'solver_diagnostic.json',
                           {'time_s':float(t), 'status':status,
                            'diagnostic':controller.last_diagnostic})
                print('Stopped at', t, status)
                break
            if status == 'fallback_braking':
                write_json(out/'solver_diagnostic.json',
                           {'time_s':float(t), 'status':status,
                            'diagnostic':controller.last_diagnostic})
            q = q + controller.dt*u
            previous = u
    finally:
        if video is not None:
            video.close()
        if renderer is not None:
            renderer.close()
    if rows:
        with (out/'metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary = {'status': ('completed' if len(rows)==len(times)-1 and all(x['status']=='solved' for x in rows) else ('completed_with_fallback' if len(rows)==len(times)-1 else rows[-1]['status'])) if rows else 'no_steps',
               'steps':len(rows), 'completed':len(rows)==len(times)-1 and all(x['status']=='solved' for x in rows),
               'p99_solver_ms':float(np.percentile([x['solver_ms'] for x in rows],99)) if rows else None,
               'max_solver_ms':max((x['solver_ms'] for x in rows),default=None),
               'min_self_distance_m':min((x['self_distance_m'] for x in rows),default=None),
               'min_lower_clearance_m':min((x['lower_clearance_m'] for x in rows),default=None),
               'max_position_error_m':max((x['pos_error_m'] for x in rows),default=None),
               'fallback_steps':sum(x['status']=='fallback_braking' for x in rows),
               'approach_steps':approach_steps, 'effective_horizon_steps':controller.N,
               'notes':'Offline simulation only; sampled collision validation is not continuous-time safety.'}
    write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary['completed'] else 4


if __name__ == '__main__':
    raise SystemExit(main())
