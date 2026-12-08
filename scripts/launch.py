#!/usr/bin/env python3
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

def check(command: str) -> None:
    if shutil.which(command) is None:
        raise RuntimeError(f"Required command not found: {command}")

def running_container(name: str) -> bool:
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", name],
        capture_output=True, text=True, check=False)
    return result.returncode == 0 and result.stdout.strip() == "true"

def remove_stale(name: str) -> None:
    result = subprocess.run(
        ["docker", "container", "inspect", name],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if result.returncode == 0:
        subprocess.run(["docker", "rm", "-f", name], check=True)

def gpu_healthy() -> bool:
    return subprocess.run(
        ["nvidia-smi"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False).returncode == 0

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch imitation-learning Docker environments")
    parser.add_argument("mode", choices=("training", "runtime"))
    parser.add_argument("--image")
    parser.add_argument("--name")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--keep", action="store_true", help="Do not use --rm")
    args, command = parser.parse_known_args()
    if command and command[0] == "--":
        command = command[1:]
    args.command = command
    return args

def main() -> None:
    args = parse_args()
    check("docker")
    if not ROOT.is_dir():
        raise RuntimeError(f"Workspace not found: {ROOT}")

    user = os.environ.get("USER", str(os.getuid()))
    image = args.image or os.environ.get(
        f"IMITATION_{args.mode.upper()}_IMAGE", DEFAULT_IMAGES[args.mode])
    name = args.name or f"imitation_{args.mode}_{user}"
    remove_stale(name)

    use_gpu = not args.no_gpu
    if use_gpu and not gpu_healthy():
        raise RuntimeError(
            "nvidia-smi failed. Repair the host NVIDIA driver or relaunch with --no-gpu.")

    cmd = ["docker", "run"]
    if not args.keep:
        cmd.append("--rm")
    cmd += [
        "--name", name,
        "--network=host",
        "--ipc=host",
        "--shm-size=16g",
        "--workdir=/workspace",
        "--env", "IMITATION_WS_ROOT=/workspace",
        "--env", f"HF_TOKEN={os.environ.get('HF_TOKEN', '')}", 
        "--env", f"HF_HOME=/workspace/.cache/huggingface",
        "--env", f"WANDB_API_KEY={os.environ.get('WANDB_API_KEY', '')}", 
        "--volume", f"{ROOT}:/workspace:rw",
    ]
    if use_gpu:
        cmd += ["--gpus", "all"]

    if args.mode == "runtime":
        cmd += [
            "--privileged",
            "--volume", "/dev/bus/usb:/dev/bus/usb:rw",
        ]

    if sys.stdin.isatty() and sys.stdout.isatty():
        cmd += ["--interactive", "--tty"]
    else:
        cmd.append("--interactive")

    container_command = args.command
    cmd += [image] + (container_command or ["bash"])

    print(f"Workspace: {ROOT}")
    print(f"Mode: {args.mode}")
    print(f"Image: {image}")
    print(f"Container: {name}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
