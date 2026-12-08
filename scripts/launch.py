#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = {
    "training": "imitation-training:latest",
    "runtime": "imitation-runtime:latest",
}
SECRET_ENVIRONMENT_VARIABLES = ("HF_TOKEN", "WANDB_API_KEY")


def require_command(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f"Required command was not found in PATH: {command}")


def image_exists(image: str) -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def remove_existing_container(name: str, force: bool) -> None:
    result = subprocess.run(
        ["docker", "container", "inspect", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return
    if not force:
        raise RuntimeError(
            f"Container '{name}' already exists. Use --replace to remove it explicitly."
        )
    print(f"Removing existing container: {name}")
    subprocess.run(["docker", "rm", "--force", name], check=True)


def gpu_healthy() -> bool:
    return subprocess.run(
        ["nvidia-smi"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the training or ROS runtime imitation-learning container."
    )
    parser.add_argument("mode", choices=tuple(DEFAULT_IMAGES))
    parser.add_argument("--image", help="Override the Docker image name.")
    parser.add_argument("--name", help="Override the container name.")
    parser.add_argument("--no-gpu", action="store_true", help="Do not expose an NVIDIA GPU.")
    parser.add_argument("--keep", action="store_true", help="Keep the container after exit.")
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove an existing container with the same name (default: true).",
    )
    parser.add_argument(
        "--read-only-workspace",
        action="store_true",
        help="Mount /workspace read-only. Not suitable for training outputs.",
    )
    args, command = parser.parse_known_args()
    if command[:1] == ["--"]:
        command = command[1:]
    args.command = command
    return args


def append_forwarded_environment(command: list[str], variable: str) -> None:
    # Passing only the variable name prevents the secret value from appearing
    # in Python tracebacks or the docker command representation.
    if os.environ.get(variable):
        command.extend(["--env", variable])


def main() -> None:
    args = parse_args()
    require_command("docker")

    if not ROOT.is_dir():
        raise RuntimeError(f"Workspace was not found: {ROOT}")

    user = os.environ.get("USER") or str(os.getuid())
    image = args.image or os.environ.get(
        f"IMITATION_{args.mode.upper()}_IMAGE", DEFAULT_IMAGES[args.mode]
    )
    name = args.name or f"imitation_{args.mode}_{user}"

    if not image_exists(image):
        raise RuntimeError(
            f"Docker image '{image}' does not exist. Build it before launching."
        )

    remove_existing_container(name, args.replace)

    use_gpu = not args.no_gpu
    if use_gpu and not gpu_healthy():
        raise RuntimeError(
            "nvidia-smi failed. Repair the host NVIDIA driver or use --no-gpu."
        )

    workspace_mode = "ro" if args.read_only_workspace else "rw"
    command = ["docker", "run"]
    if not args.keep:
        command.append("--rm")

    command.extend(
        [
            "--name",
            name,
            "--network=host",
            "--ipc=host",
            "--shm-size=16g",
            "--workdir=/workspace",
            "--env",
            "IMITATION_WS_ROOT=/workspace",
            "--env",
            "HF_HOME=/workspace/.cache/huggingface",
            "--env",
            "TORCH_HOME=/workspace/.cache/torch",
            "--volume",
            f"{ROOT}:/workspace:{workspace_mode}",
        ]
    )

    for variable in SECRET_ENVIRONMENT_VARIABLES:
        append_forwarded_environment(command, variable)

    if use_gpu:
        command.extend(["--gpus", "all"])

    if args.mode == "runtime":
        command.extend(
            [
                "--privileged",
                "--volume",
                "/dev/bus/usb:/dev/bus/usb:rw",
            ]
        )

    if sys.stdin.isatty() and sys.stdout.isatty():
        command.extend(["--interactive", "--tty"])
    else:
        command.append("--interactive")

    container_command = args.command or ["bash"]
    command.extend([image, *container_command])

    print(f"Workspace: {ROOT}")
    print(f"Mode: {args.mode}")
    print(f"Image: {image}")
    print(f"Container: {name}")
    print(f"GPU: {'enabled' if use_gpu else 'disabled'}")

    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
