#!/usr/bin/env bash
set -euo pipefail

echo "=================================================="
echo "Configuring NVIDIA Container Toolkit for Docker"
echo "=================================================="

# Check whether NVIDIA driver is installed
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[ERROR] NVIDIA driver not found."
    echo "Please install the NVIDIA GPU driver before continuing."
    exit 1
fi

echo "[INFO] NVIDIA driver detected:"
nvidia-smi

echo
echo "[INFO] Adding NVIDIA Container Toolkit repository..."

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

echo
echo "[INFO] Installing NVIDIA Container Toolkit..."

sudo apt update
sudo apt install -y nvidia-container-toolkit

echo
echo "[INFO] Configuring Docker runtime..."

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo
echo "[INFO] Available Docker runtimes:"
docker info | grep -i runtime || true

echo
echo "[INFO] Testing GPU access inside Docker..."

docker run --rm --gpus all \
    nvidia/cuda:12.4.1-base-ubuntu22.04 \
    nvidia-smi

echo
echo "=================================================="
echo "NVIDIA Docker configuration completed successfully."
echo "You can now run:"
echo "    ./run_gello.sh"
echo "=================================================="