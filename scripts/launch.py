#!/usr/bin/env python3
"""Launch training/runtime containers with external Toshiba dataset/output bind mounts.
"""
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
OUTPUTS_ROOT: Final = Path('/mnt/toshiba/yuki/imitation_ws/outputs')
TOSHIBA_MOUNT: Final = Path('/mnt/toshiba')
DEFAULT_IMAGES: Final = {'training': 'imitation-training:latest', 'runtime': 'imitation-runtime:latest'}
SECRET_ENVIRONMENT_VARIABLES: Final = ('HF_TOKEN', 'WANDB_API_KEY')
PYTHON_PACKAGES: Final = ('act_pkg', 'touch_pkg', 'diffusion_pkg', 'flow_pkg', 'mpc_pkg')
# MPC_STEP1_PACKAGE: optional fifth editable ROS/Python package.


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f'Required command was not found in PATH: {command}')


def run_quiet(arguments: list[str]) -> subprocess.CompletedProcess:

    return subprocess.run(
        arguments,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )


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
        description='Launch an imitation-learning training or ROS runtime container.'
    )
    parser.add_argument('mode', choices=tuple(DEFAULT_IMAGES))
    parser.add_argument('--image', help='Override the Docker image name.')
    parser.add_argument('--name', help='Override the container name.')
    parser.add_argument('--no-gpu', action='store_true')
    parser.add_argument('--mujoco-gl', choices=('osmesa', 'egl', 'glfw'), default=None)
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--replace', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--read-only-workspace', action='store_true')
    parser.add_argument('--gui', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--privileged', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        '--install-workspace-python',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Install workspace packages including runtime mpc_pkg on startup.',
    )
    parser.add_argument('--datasets-root', type=Path, default=DATASETS_ROOT)
    parser.add_argument('--outputs-root', type=Path, default=OUTPUTS_ROOT)

    arguments, command = parser.parse_known_args()
    arguments.command = command[1:] if command[:1] == ['--'] else command
    return arguments


def forward_secret(command: list[str], variable: str) -> None:
    if os.environ.get(variable):
        command.extend(['--env', variable])


def enable_x11_for_root() -> bool:
    require_command('xhost')
    if subprocess.run(['xhost', '+SI:localuser:root'], check=False).returncode:
        raise RuntimeError('xhost could not authorize container root')
    return True


def disable_x11_for_root() -> None:
    subprocess.run(
        ['xhost', '-SI:localuser:root'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def training_bootstrap(command: list[str]) -> list:
    """Install workspace Python packages, then execute the user command.

    This is deliberately pip-only. The training image has no ROS/colcon and
    must never source /workspace/install/setup.bash.
    """
    lines = ['set -Eeuo pipefail']
    for name in PYTHON_PACKAGES[:-1]:
        path = f'/workspace/src/{name}'
        lines.extend([
            f'if [[ -f {shlex.quote(path + "/pyproject.toml")} ]]; then',
            ' python3 -m pip install --no-cache-dir --no-deps --no-build-isolation '
            f'--editable {shlex.quote(path)}',
            'fi',
        ])
    lines.append('exec ' + shlex.join(command) if command else 'exec bash')
    return ['bash', '-lc', '\n'.join(lines)]


def validate_toshiba_mount(path: Path, directory_name: str) -> Path:
    """Fail closed when Toshiba is unmounted; never write data to SSD fallback."""
    if not TOSHIBA_MOUNT.is_mount():
        raise RuntimeError(f'Toshiba HDD is not mounted at {TOSHIBA_MOUNT}')

    if not path.is_dir():
        raise FileNotFoundError(f'{directory_name} directory not found: {path}')

    resolved = path.expanduser().resolve(strict=True)
    mount = TOSHIBA_MOUNT.resolve(strict=True)

    if resolved == mount or mount not in resolved.parents:
        raise ValueError(
            f'{directory_name} must reside below Toshiba mount: {resolved}'
        )

    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise ValueError(
            f'{directory_name} mount must be external to the workspace'
        )

    return resolved


def validate_dataset_mount(path: Path) -> Path:
    """Fail closed when Toshiba is unmounted; never write data to SSD fallback."""
    return validate_toshiba_mount(path, 'Datasets')


def validate_outputs_mount(path: Path) -> Path:
    """Fail closed when Toshiba is unmounted; never write outputs to SSD fallback."""
    return validate_toshiba_mount(path, 'Outputs')


def bind_mount(source: Path, target: str, readonly: bool = False) -> str:
    # Docker --mount fails if source does not exist, unlike -v.
    if ',' in str(source):
        raise ValueError('Docker bind mount source cannot contain a comma')
    return (
        f'type=bind,source={source},target={target}'
        + (',readonly' if readonly else '')
    )


def main() -> None:
    arguments = parse_args()
    require_command('docker')

    if not ROOT.is_dir():
        raise RuntimeError(f'Workspace was not found: {ROOT}')

    datasets_root = validate_dataset_mount(arguments.datasets_root)
    outputs_root = validate_outputs_mount(arguments.outputs_root)

    if datasets_root == outputs_root:
        raise ValueError(
            'Datasets and outputs directories must be different.'
        )

    user = os.environ.get('USER') or str(os.getuid())
    image = arguments.image or os.environ.get(
        f'IMITATION_{arguments.mode.upper()}_IMAGE',
        DEFAULT_IMAGES[arguments.mode],
    )
    name = arguments.name or f'imitation_{arguments.mode}_{user}'

    if not image_exists(image):
        raise RuntimeError(f"Docker image '{image}' does not exist. Build it first.")

    # Check selected IMAGE, not host interpreter; avoid stale :latest tags.
    if arguments.mode == 'runtime':
        probe = subprocess.run(
            [
                'docker', 'run', '--rm',
                '--entrypoint', 'python3',
                image,
                '-c',
                'import mujoco, casadi, numpy; '
                'print(mujoco.__version__, casadi.__version__, numpy.__version__)',
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        if probe.returncode:
            raise RuntimeError(
                f"Runtime image {image!r} lacks working MPC dependencies:\n"
                + probe.stdout
                + probe.stderr
            )

        print('Runtime image MPC preflight:', probe.stdout.strip())

    use_gpu = not arguments.no_gpu

    if use_gpu and not gpu_is_available():
        raise RuntimeError(
            'nvidia-smi failed. Repair NVIDIA support or use --no-gpu.'
        )

    gui_requested = arguments.gui

    if gui_requested is None:
        gui_requested = (
            arguments.mode == 'runtime'
            and bool(os.environ.get('DISPLAY'))
        )

    if gui_requested and not os.environ.get('DISPLAY'):
        raise RuntimeError('GUI requested, but DISPLAY is not set')

    if gui_requested and not Path('/tmp/.X11-unix').is_dir():
        raise RuntimeError(
            'GUI requested, but /tmp/.X11-unix is unavailable'
        )

    readonly = arguments.read_only_workspace

    command = ['docker', 'run']

    if not arguments.keep:
        command.append('--rm')

    command.extend([
        '--name', name,
        '--network=host',
        '--ipc=host',
        '--shm-size=16g',
        '--workdir=/workspace',
        '--env', 'IMITATION_WS_ROOT=/workspace',
        '--env', 'HF_HOME=/workspace/.cache/huggingface',
        '--env', 'TORCH_HOME=/workspace/.cache/torch',
        '--env',
        f'INSTALL_WORKSPACE_PYTHON={int(arguments.install_workspace_python)}',

        # Workspace bind mount.
        '--mount', bind_mount(ROOT, '/workspace', readonly),

        # External Toshiba datasets bind mount.
        '--mount', bind_mount(
            datasets_root,
            '/workspace/datasets',
            readonly,
        ),

        # External Toshiba outputs bind mount.
        '--mount', bind_mount(
            outputs_root,
            '/workspace/outputs',
            readonly,
        ),
    ])

    for variable in SECRET_ENVIRONMENT_VARIABLES:
        forward_secret(command, variable)

    if use_gpu:
        command.extend(['--gpus', 'all'])

    if arguments.mode == 'runtime':
        renderer = arguments.mujoco_gl or (
            'glfw' if gui_requested else 'osmesa'
        )

        command.extend(['--env', f'MUJOCO_GL={renderer}'])

        if renderer in ('osmesa', 'egl'):
            command.extend([
                '--env',
                f'PYOPENGL_PLATFORM={renderer}',
            ])

        if arguments.privileged:
            command.append('--privileged')

        command.extend([
            '--volume',
            '/dev/bus/usb:/dev/bus/usb:rw',
        ])

    authorized = False

    try:
        if gui_requested:
            authorized = enable_x11_for_root()

            command.extend([
                '--env', f"DISPLAY={os.environ['DISPLAY']}",
                '--env', 'QT_X11_NO_MITSHM=1',
                '--volume', '/tmp/.X11-unix:/tmp/.X11-unix:rw',
            ])

        command.append('--interactive')

        if sys.stdin.isatty() and sys.stdout.isatty():
            command.append('--tty')

        container_command = arguments.command or ['bash']

        # container_entrypoint.sh already runs pip install -e for workspace packages.
        command.extend([image, *container_command])

        print(
            f'Workspace: {ROOT}\n'
            f'Datasets: {datasets_root} -> /workspace/datasets\n'
            f'Outputs: {outputs_root} -> /workspace/outputs'
        )

        print(
            f'Mode: {arguments.mode}\n'
            f'Image: {image}\n'
            f'Container: {name}'
        )

        print(f'GPU: {"enabled" if use_gpu else "disabled"}')
        print(f'X11 GUI: {"enabled" if gui_requested else "disabled"}')

        print(
            'Workspace Python: '
            + (
                'entrypoint editable install'
                if arguments.install_workspace_python
                else 'disabled'
            )
        )

        remove_existing_container(name, arguments.replace)
        subprocess.run(command, check=True)

    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error

    finally:
        if authorized:
            disable_x11_for_root()


if __name__ == '__main__':
    main()