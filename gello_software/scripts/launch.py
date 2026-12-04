#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
from pathlib import Path

IMAGE = os.environ.get("GELLO_DOCKER_IMAGE", "gello:latest")
SERIAL_BY_ID = Path(
    os.environ.get(
        "GELLO_SERIAL_BY_ID",
        "/dev/serial/by-id/"
        "usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0",
    )
)


def require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} was not found: {path}")


def remove_stale_container(container_name: str) -> None:
    result = subprocess.run(
        ["docker", "container", "inspect", container_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode == 0:
        print(f"Removing stale container: {container_name}")
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            check=True,
        )


def run_docker_container() -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("docker was not found in PATH")

    user = os.environ.get("USER") or str(os.getuid())
    container_name = f"gello_{user}"

    script_dir = Path(__file__).resolve().parent
    gello_path = script_dir.parent.resolve()
    require_path(gello_path / "setup.py", "GELLO setup.py")
    require_path(SERIAL_BY_ID, "GELLO FTDI serial device")

    serial_device = SERIAL_BY_ID.resolve(strict=True)
    print(f"Repository: {gello_path}")
    print(f"GELLO serial device: {SERIAL_BY_ID} -> {serial_device}")

    remove_stale_container(container_name)

    cmd = [
        "docker", "run",
        "--runtime=nvidia",
        "--rm",
        "--name", container_name,
        "--privileged",
        "--network=host",
        "--ipc=host",
        "--workdir=/gello",
        "--env", f"DISPLAY={os.environ.get('DISPLAY', ':0')}",
        "--env", "QT_X11_NO_MITSHM=1",
        "--volume", f"{gello_path}:/gello:rw",
        "--volume", "/tmp/.X11-unix:/tmp/.X11-unix:rw",
        "--volume", "/dev/bus/usb:/dev/bus/usb:rw",
        "--device", f"{serial_device}:{serial_device}",
        "--volume", "/dev/serial/by-id:/dev/serial/by-id:ro",
    ]

    # Optional persistent host directory retained from the existing workflow.
    host_homefolder = Path("/home/gello")
    if host_homefolder.exists():
        cmd += ["--volume", f"{host_homefolder}:/homefolder:rw"]

    # Xauthority options must appear before the image name.
    xauth = Path(
        os.environ.get("XAUTHORITY", str(Path.home() / ".Xauthority"))
    ).expanduser()
    if xauth.is_file():
        cmd += [
            "--env", "XAUTHORITY=/tmp/.docker.xauth",
            "--volume", f"{xauth}:/tmp/.docker.xauth:ro",
        ]
    else:
        print(
            f"Warning: Xauthority file not found at {xauth}; "
            "OpenCV/MuJoCo windows may require `xhost +si:localuser:root`.",
            file=sys.stderr,
        )

    if sys.stdin.isatty() and sys.stdout.isatty():
        cmd.append("--interactive")
        cmd.append("--tty")
    else:
        cmd.append("--interactive")

    # ENTRYPOINT performs editable GELLO and DynamixelSDK installation.
    cmd += [IMAGE, "bash"]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    run_docker_container()
