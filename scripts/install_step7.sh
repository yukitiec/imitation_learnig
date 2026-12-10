#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="${1:-$HOME/imitation_ws}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cp -a "${SCRIPT_DIR}/../touch_pkg" "${ROOT}/src/touch_pkg"
if ! grep -Fxq 'h5py==3.14.0' "${ROOT}/requirements_train.txt"; then
  printf '\nh5py==3.14.0\n' >> "${ROOT}/requirements_train.txt"
fi
printf 'Installed touch_pkg Step 7 into %s\n' "${ROOT}"
