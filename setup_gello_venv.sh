#!/usr/bin/env bash
set -euo pipefail

echo "Move to gello_software"
cd gello_software

echo "Installing uv..."
curl -LsSf https://astral.sh/uv/install.sh | sh

export PATH="$HOME/.local/bin:$PATH"

echo "Creating virtual environment..."
uv venv --python 3.11

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Initializing submodules..."
git submodule update --init --recursive

echo "Installing dependencies..."
uv pip install -r requirements.txt

echo "Installing project..."
uv pip install -e .

echo "Installing DynamixelSDK..."
uv pip install -e third_party/DynamixelSDK/python

echo "Building Docker image..."
docker build . -t gello:latest

echo "Setup complete."