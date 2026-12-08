#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="$(
    cd \
        "$(dirname "${BASH_SOURCE[0]}")/.." &&
    pwd
)"

readonly LEROBOT_ROOT="${ROOT}/external/lerobot"
readonly REQUIRED_LEROBOT_TAG="v0.4.3"

log()
{
    printf '[build-images] %s\n' "$*"
}


fail()
{
    printf '[build-images] ERROR: %s\n' "$*" >&2
    exit 1
}


if ! command -v docker >/dev/null 2>&1; then
    fail "docker was not found in PATH."
fi


if [[ ! -d "${LEROBOT_ROOT}/.git" ]]; then
    fail \
        "LeRobot checkout was not found at ${LEROBOT_ROOT}. " \
        "Clone the official repository before building."
fi


current_tag="$(
    git \
        -C "${LEROBOT_ROOT}" \
        describe \
        --tags \
        --exact-match \
        2>/dev/null ||
    true
)"


if [[ "${current_tag}" != "${REQUIRED_LEROBOT_TAG}" ]]; then
    cat >&2 <<EOF
[build-images] ERROR: Incompatible LeRobot checkout.

Required:
  ${REQUIRED_LEROBOT_TAG}

Current:
  ${current_tag:-not at an exact tag}

Fix:
  cd "${LEROBOT_ROOT}"
  git fetch --tags --prune
  git checkout "${REQUIRED_LEROBOT_TAG}"
EOF

    exit 1
fi


commit="$(
    git \
        -C "${LEROBOT_ROOT}" \
        rev-parse \
        HEAD
)"


log \
    "Using LeRobot ${current_tag} at commit ${commit}"


cd "${ROOT}"


log \
    "Building imitation-training:latest"

docker build \
    --progress=plain \
    --file docker/Dockerfile.training \
    --tag imitation-training:latest \
    .


log \
    "Building imitation-runtime:latest"

docker build \
    --progress=plain \
    --file docker/Dockerfile.runtime \
    --tag imitation-runtime:latest \
    .


log \
    "Both images built successfully."