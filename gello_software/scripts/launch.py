import os
import subprocess


def run_docker_container():
    user = os.getenv("USER")
    container_name = f"gello_{user}"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    gello_path = os.path.abspath(os.path.join(script_dir, ".."))
    volume_mapping = f"{gello_path}:/gello"
    xauth = os.environ.get(
        "XAUTHORITY",
        os.path.expanduser("~/.Xauthority")
    )

    cmd = [
        "docker",
        "run",
        "--runtime=nvidia",
        "--rm",
        "--name",
        container_name,
        "--privileged",
        "--net=host",

        # X11 forwarding
        "-e", f"DISPLAY={os.environ.get('DISPLAY', ':0')}",
        "-v", "/tmp/.X11-unix:/tmp/.X11-unix:rw",
    
        # Volumes
        "--volume", volume_mapping,
        "--volume", "/home/gello:/homefolder",
        "--volume", "/dev/serial/by-id/:/dev/serial/by-id/",

        "-it",
        "gello:latest",
        "bash",
        "-c",
        "pip install -e third_party/DynamixelSDK/python && exec bash",
    ]

    #X11 authority
    if os.path.exists(xauth):
        cmd.extend([
            "-e", f"XAUTHORITY={xauth}",
            "-v", f"{xauth}:{xauth}:rw",
        ])


    subprocess.run(cmd)


if __name__ == "__main__":
    run_docker_container()
