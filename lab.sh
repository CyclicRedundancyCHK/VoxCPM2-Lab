#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
runtime="$HOME/.local/share/voxcpm2-lab"
[[ ! -L "$runtime" && ! -L "$runtime/venv" ]] || { echo 'Unsafe runtime path' >&2; exit 1; }
mkdir -p "$runtime"
[[ -O "$runtime" && "$(realpath "$runtime")" == "$runtime" ]] || exit 1
chmod 700 "$runtime"
mkdir -p "$runtime"/{cache,tmp,hf,state}
unset PYTHONHOME VLLM_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
export PYTHONNOUSERSITE=1 PIP_USER=false PYTHONUTF8=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/vendor/VoxCPM:$PWD" PYTHONPYCACHEPREFIX="$runtime/cache/pyc"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_DO_NOT_TRACK=1
export HF_HOME="$runtime/hf" HF_HUB_CACHE="$runtime/hf/hub" HF_MODULES_CACHE="$runtime/hf/modules"
export XDG_CACHE_HOME="$runtime/cache" TMPDIR="$runtime/tmp" NUMBA_CACHE_DIR="$runtime/cache/numba"
export TRITON_CACHE_DIR="$runtime/cache/triton" TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torch"
export VLLM_CACHE_ROOT="$runtime/cache/vllm" PIP_DISABLE_PIP_VERSION_CHECK=1
export TQDM_DISABLE=1
case "${1:-}" in train|train-grid|lora-smoke) export CUBLAS_WORKSPACE_CONFIG=:4096:8 ;; esac
if [[ ${1:-} == setup ]]; then
    shift
    exec bash scripts/voxcpm2/setup.sh "$@"
fi
export VIRTUAL_ENV="$runtime/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python="$VIRTUAL_ENV/bin/python"
if [[ ! -x "$python" ]]; then
    echo "请先运行 lab.cmd setup 或 bash lab.sh setup" >&2
    exit 1
fi
case "${1:-}" in
    setup-eval)
        exec "$python" -m pip install --target "$runtime/evaluation-deps" --no-deps --upgrade -r requirements-eval.lock ;;
    setup-tests)
        exec "$python" -m pip install --target "$runtime/test-deps" --no-deps -r requirements-test.lock ;;
    test)
        shift
        export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PYTHONPATH:$runtime/test-deps"
        exec "$python" -m pytest -q "$@" ;;
    python) shift; exec "$python" "$@" ;;
    start|stop|status) exec "$python" scripts/voxcpm2/runtime.py "$@" ;;
    *) exec "$python" -m voxlab "$@" ;;
esac
