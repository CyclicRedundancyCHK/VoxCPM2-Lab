"""A native run and a streaming service must never race for this project's GPU."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from scripts.voxcpm2.model_artifacts import REVISION, approved_files, verify_model
from scripts.voxcpm2.runtime import identity
from .paths import MODEL, ROOT, RUNTIME, STATE
from .voice.reference import Reference


def check_runtime():
    if (Path(sys.prefix).resolve() != RUNTIME / 'venv' or RUNTIME.resolve() != RUNTIME
            or RUNTIME.stat().st_uid != os.getuid()):
        raise RuntimeError('请使用 lab.cmd 或 bash lab.sh 运行。')


def check_model():
    check_runtime()
    entries = approved_files(ROOT)
    print('正在校验模型 SHA-256 …')
    verify_model(MODEL, entries)
    return sum(info['bytes'] for info in entries.values())


def doctor():
    from .contracts import capabilities
    from scripts.voxcpm2.setup_runtime import verify_packages
    from scripts.voxcpm2.patch_runtime import POLICY, verify
    from importlib.metadata import version
    model_bytes = check_model()
    pins = verify_packages()
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    import torch
    import voxcpm
    if not Path(voxcpm.__file__).is_relative_to(ROOT / 'vendor/VoxCPM'):
        raise RuntimeError('未使用工程内的 VoxCPM 源码。')
    if not torch.cuda.is_available():
        raise RuntimeError('WSL 中未检测到 CUDA GPU。')
    vendor = ROOT / 'vendor/VoxCPM'
    changed = []
    for line in (vendor/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if not (vendor/name).exists() or hashlib.sha256((vendor/name).read_bytes()).hexdigest() != digest:
            changed.append(name)
    verify()
    result = {'model_revision': REVISION, 'model_bytes': model_bytes, 'model_files': len(approved_files(ROOT)),
              'model_path': str(MODEL), 'reference_sha256': Reference.default().digest(),
              'python': sys.version.split()[0], 'prefix': sys.prefix, 'source': voxcpm.__file__,
              'vendor_changes': changed, 'locked_packages': len(pins), 'versions': {
                  k: version(k) for k in ('voxcpm', 'vllm', 'vllm-omni', 'torch', 'av')},
              'gpu': torch.cuda.get_device_name(), 'cancel_patch': 'v3', 'speech_policy': POLICY,
              'inference_verified': False, 'capabilities': capabilities()}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


@contextmanager
def native_run():
    check_runtime()
    with (STATE/'manage.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('另一个实验或管理命令正在运行。') from None
        record = STATE/'process.json'
        if record.exists():
            saved = json.loads(record.read_text())
            if identity(saved['pid']) == saved['identity']:
                raise RuntimeError('流式引擎正在运行，请先用 lab.cmd stop 释放显存。')
        check_model()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('WSL 中未检测到 CUDA GPU。')
        yield


def manage(action, owner):
    command = [sys.executable, str(ROOT/'scripts/voxcpm2/runtime.py'), action, '--owner', owner]
    response = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    if response.returncode != 0:
        raise RuntimeError(f'流式引擎 {action} 失败。')
    return json.loads(response.stdout.splitlines()[-1])


@contextmanager
def streaming_engine():
    check_runtime()
    owner = secrets.token_hex(12)
    started = time.monotonic()
    print('正在启动或连接本项目的流式引擎 …')
    state = manage('start', owner)
    try:
        deadline = time.monotonic() + 300
        while state['status'] == 'STARTING' and time.monotonic() < deadline:
            time.sleep(2)
            state = manage('status', owner)
        if state['status'] != 'READY':
            raise RuntimeError('流式引擎未就绪，详情见 WSL 的 ' + str(STATE/'inference.log'))
        yield {'ready_ms': round(1000*(time.monotonic()-started)), 'clients': state.get('clients')}
    finally:
        # The managed process compares the owner ID even when a previous
        # service was reused or another session has since started one.
        if manage('stop', owner)['status'] == 'STOPPED':
            print('已关闭临时流式引擎。')
