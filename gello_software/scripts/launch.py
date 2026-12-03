import os
import subprocess

# Change the path to the port:
serial_by_id = (
    "/dev/serial/by-id/"
    ## TO REWRITE ACCORDING TO YOU SETTINGS
    ## RUN THIS COMMAND :
    ## ls /dev/serial/by-id
    #######################################
    "usb-FTDI_USB__-__Serial_Converter_FTB8HNLG-if00-port0"
)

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

    if not os.path.exists(serial_by_id):
        raise FileNotFoundError(
            f"GELLO serial device was not found: {serial_by_id}\n"
            "Connect the FTDI adapter before launching the container."
        )

    serial_device = os.path.realpath(serial_by_id)

    print(f"GELLO serial device: {serial_by_id} -> {serial_device}")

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

        # GELLO serial device
        "--device",
        f"{serial_device}:{serial_device}",
        "--volume",
        "/dev/serial/by-id:/dev/serial/by-id:ro",

        "-it",

        "gello:latest",

        "bash",

        "-lc",

        (
            "python3 -c "
            "\"from gello.agents.gello_agent import GelloAgent\" "
            ">/dev/null 2>&1 "
            "|| (cd /gello && python3 -m pip install -e .); "
            "python3 -m pip install -e third_party/DynamixelSDK/python >/dev/null 2>&1; "
            "exec bash"
        ),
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
