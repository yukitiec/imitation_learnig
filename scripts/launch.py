#!/usr/bin/env python3
"""Launch training/runtime containers with an external Toshiba dataset bind mount."""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
DATASETS_ROOT: Final = Path('/mnt/toshiba/yuki/imitation_ws/datasets')
TOSHIBA_MOUNT: Final = Path('/mnt/toshiba')
DEFAULT_IMAGES: Final = {
    'training': 'imitation-training:latest',
    'runtime': 'imitation-runtime:latest',
}
SECRET_ENVIRONMENT_VARIABLES: Final = ('HF_TOKEN', 'WANDB_API_KEY')
PYTHON_PACKAGES: Final = ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg', 'mpc_pkg')
# MPC_STEP1_PACKAGE: optional fifth editable ROS/Python package.



def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f'Required command was not found in PATH: {command}')


def run_quiet(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(arguments, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, text=True, check=False)


def image_exists(image: str) -> bool:
    return run_quiet(['docker', 'image', 'inspect', image]).returncode == 0


def remove_existing_container(name: str, replace: bool) -> None:
    if run_quiet(['docker', 'container', 'inspect', name]).returncode != 0:
        return
    if not replace:
        raise RuntimeError(f"Container '{name}' already exists. Use --replace to remove it.")
    print(f'Removing existing container: {name}')
    subprocess.run(['docker', 'rm', '--force', name], check=True)


def gpu_is_available() -> bool:
    return run_quiet(['nvidia-smi']).returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Launch an imitation-learning training or ROS runtime container.')
    parser.add_argument('mode', choices=tuple(DEFAULT_IMAGES))
    parser.add_argument('--image', help='Override the Docker image name.')
    parser.add_argument('--name', help='Override the container name.')
    parser.add_argument('--no-gpu', action='store_true')
    parser.add_argument('--mujoco-gl', choices=('osmesa', 'egl', 'glfw'), default=None,
                        help='MuJoCo renderer; defaults to osmesa when headless.')
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--replace', action=argparse.BooleanOptionalAction, default=True,
                        help='Replace an existing container with the same name (default: true).')
    parser.add_argument('--read-only-workspace', action='store_true')
    parser.add_argument('--gui', action=argparse.BooleanOptionalAction, default=None,
                        help='Forward host X11. Defaults to enabled for runtime when DISPLAY is set.')
    parser.add_argument('--privileged', action=argparse.BooleanOptionalAction, default=True,
                        help='Use privileged mode for runtime (default: true).')
    parser.add_argument('--install-workspace-python', action=argparse.BooleanOptionalAction,
                        default=True, help='In training mode, install act_pkg, touch_pkg, '
                        'diffusion_pkg and flow_pkg editable before the requested command.')
    parser.add_argument('--datasets-root', type=Path, default=DATASETS_ROOT,
                        help='Host datasets directory on Toshiba HDD.')
    arguments, command = parser.parse_known_args()
    if command[:1] == ['--']:
        command = command[1:]
    arguments.command = command
    return arguments


def forward_secret(command: list[str], variable: str) -> None:
    if os.environ.get(variable):
        command.extend(['--env', variable])


def enable_x11_for_root() -> bool:
    require_command('xhost')
    result = subprocess.run(['xhost', '+SI:localuser:root'], check=False, text=True)
    if result.returncode != 0:
        raise RuntimeError('xhost could not authorize container root for the X server')
    return True


def disable_x11_for_root() -> None:
    subprocess.run(['xhost', '-SI:localuser:root'], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)


def training_bootstrap(command: list[str]) -> list[str]:
    """Install workspace Python packages, then execute the user command.

    This is deliberately pip-only. The training image has no ROS/colcon and
    must never source /workspace/install/setup.bash.
    """
    package_paths = [f'/workspace/src/{name}' for name in PYTHON_PACKAGES]
    lines = ['set -Eeuo pipefail']
    for path in package_paths:
        lines.extend([
            f'if [[ -f {shlex.quote(path + "/pyproject.toml")} ]]; then',
            ' python3 -m pip install --disable-pip-version-check '
            '--root-user-action=ignore --no-cache-dir --no-deps '
            f'--editable {shlex.quote(path)}',
            'fi',
        ])
    lines.append('exec ' + shlex.join(command) if command else 'exec bash')
    return ['bash', '-lc', '\n'.join(lines)]


def validate_dataset_mount(path: Path) -> Path:
    """Fail closed when Toshiba is unmounted; never write data to the SSD fallback."""
    if not TOSHIBA_MOUNT.is_mount():
        raise RuntimeError(f'Toshiba HDD is not mounted at {TOSHIBA_MOUNT}')
    if not path.is_dir():
        raise FileNotFoundError(f'Datasets directory not found: {path}')
    resolved = path.expanduser().resolve(strict=True)
    mount = TOSHIBA_MOUNT.resolve(strict=True)
    if resolved == mount or mount not in resolved.parents:
        raise ValueError(f'Datasets must reside below the Toshiba mount: {resolved}')
    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise ValueError('Dataset mount must be external to the workspace')
    return resolved


def bind_mount(source: Path, target: str, readonly: bool = False) -> str:
    # Docker --mount fails if source does not exist, unlike -v.
    if ',' in str(source):
        raise ValueError('Docker bind mount source cannot contain a comma')
    return f'type=bind,source={source},target={target}' + (',readonly' if readonly else '')


def main() -> None:
    arguments = parse_args()
    require_command('docker')
    if not ROOT.is_dir():
        raise RuntimeError(f'Workspace was not found: {ROOT}')
    datasets_root = validate_dataset_mount(arguments.datasets_root)

    user = os.environ.get('USER') or str(os.getuid())
    image = arguments.image or os.environ.get(
        f'IMITATION_{arguments.mode.upper()}_IMAGE', DEFAULT_IMAGES[arguments.mode])
    name = arguments.name or f'imitation_{arguments.mode}_{user}'
    if not image_exists(image):
        raise RuntimeError(f"Docker image '{image}' does not exist. Build it first.")

    use_gpu = not arguments.no_gpu
    if use_gpu and not gpu_is_available():
        raise RuntimeError('nvidia-smi failed. Repair NVIDIA support or use --no-gpu.')

    gui_requested = arguments.gui
    if gui_requested is None:
        gui_requested = arguments.mode == 'runtime' and bool(os.environ.get('DISPLAY'))
    if gui_requested and not os.environ.get('DISPLAY'):
        raise RuntimeError('GUI forwarding was requested, but DISPLAY is not set')
    if gui_requested and not Path('/tmp/.X11-unix').is_dir():
        raise RuntimeError('GUI forwarding was requested, but /tmp/.X11-unix is unavailable')

    workspace_mode = 'ro' if arguments.read_only_workspace else 'rw'
    docker_command = ['docker', 'run']
    if not arguments.keep:
        docker_command.append('--rm')
    docker_command.extend([
        '--name', name,
        '--network=host',
        '--ipc=host',
        '--shm-size=16g',
        '--workdir=/workspace',
        '--env', 'IMITATION_WS_ROOT=/workspace',
        '--env', 'HF_HOME=/workspace/.cache/huggingface',
        '--env', 'TORCH_HOME=/workspace/.cache/torch',
        # Everything except datasets remains in the original host workspace.
        '--mount', bind_mount(ROOT, '/workspace', readonly=workspace_mode == 'ro'),
        # Nested mount shadows /workspace/datasets with the Toshiba HDD.
        '--mount', bind_mount(datasets_root, '/workspace/datasets',
                              readonly=workspace_mode == 'ro'),
    ])
    for variable in SECRET_ENVIRONMENT_VARIABLES:
        forward_secret(docker_command, variable)
    if use_gpu:
        docker_command.extend(['--gpus', 'all'])
    if arguments.mode == 'runtime':
        # MPC_STEP1_RENDERER: pass backend to the container explicitly.
        renderer = arguments.mujoco_gl or ('glfw' if gui_requested else 'osmesa')
        docker_command.extend(['--env', f'MUJOCO_GL={renderer}'])
        if renderer == 'osmesa':
            docker_command.extend(['--env', 'PYOPENGL_PLATFORM=osmesa'])
        elif renderer == 'egl':
            docker_command.extend(['--env', 'PYOPENGL_PLATFORM=egl'])

        if arguments.privileged:
            docker_command.append('--privileged')
        docker_command.extend(['--volume', '/dev/bus/usb:/dev/bus/usb:rw'])

    x11_authorized = False
    try:
        if gui_requested:
            x11_authorized = enable_x11_for_root()
            docker_command.extend([
                '--env', f"DISPLAY={os.environ['DISPLAY']}",
                '--env', 'QT_X11_NO_MITSHM=1',
                '--volume', '/tmp/.X11-unix:/tmp/.X11-unix:rw',
            ])
        docker_command.append('--interactive')
        if sys.stdin.isatty() and sys.stdout.isatty():
            docker_command.append('--tty')

        container_command = arguments.command or ['bash']
        # container_entrypoint.sh already run "pip install -e."
        #if arguments.mode == "training" and arguments.install_workspace_python:
        # container_command = training_bootstrap(container_command)
        docker_command.extend([image, *container_command])
        print(f'Workspace: {ROOT}')
        print(f'Datasets: {datasets_root} -> /workspace/datasets')
        print(f'Mode: {arguments.mode}')
        print(f'Image: {image}')
        print(f'Container: {name}')
        print(f'GPU: {"enabled" if use_gpu else "disabled"}')
        print(f'X11 GUI: {"enabled" if gui_requested else "disabled"}')
        print('Workspace Python: ' + ('entrypoint editable install' if
              arguments.install_workspace_python else 'entrypoint/default'))
        # Only replace an existing container once all mount and GPU checks pass.
        remove_existing_container(name, arguments.replace)
        subprocess.run(docker_command, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
    finally:
        if x11_authorized:
            disable_x11_for_root()


if __name__ == '__main__':
    main()
