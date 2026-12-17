#!/usr/bin/env bash
set -euo pipefail
umask 077
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$project_root/vendor/VoxCPM:$project_root"
runtime_root="$HOME/.local/share/voxcpm2-lab"
export PYTHONNOUSERSITE=1 PIP_USER=false
mkdir -p "$runtime_root"
[[ ! -L "$runtime_root" && -O "$runtime_root" ]] || exit 1
chmod go-rwx -- "$runtime_root"
if [[ ! -x "$runtime_root/venv/bin/python" ]]; then
  /usr/bin/python3.12 -m venv --without-pip "$runtime_root/venv"
fi
exec "$runtime_root/venv/bin/python" "$project_root/scripts/voxcpm2/setup_runtime.py" "$@"
