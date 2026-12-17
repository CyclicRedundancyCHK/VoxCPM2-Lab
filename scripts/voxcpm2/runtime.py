"""Own only the dedicated Linux inference process, with PID-reuse protection."""
import argparse
import fcntl
import http.client
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from scripts.voxcpm2.model_artifacts import approved_files, verify_model
from scripts.voxcpm2.patch_runtime import POLICY
from scripts.voxcpm2 import leases
from voxlab.contracts import stream_contract, write_json
from voxlab.paths import MODEL, PORT, ROOT, RUNTIME, local_secret


def readiness(port, key):
    # The health path is public even when authenticated API transport is broken.
    # Require the protected metadata endpoint to reject a missing credential first.
    def status(headers):
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
        try:
            connection.request('GET', '/v1/models', headers=headers)
            return connection.getresponse().status
        finally:
            connection.close()
    try:
        challenge = status({})
        if challenge == 200:
            return 'RESTART_REQUIRED'
        if challenge != 401:
            return 'STARTING'
        authenticated = status({'Authorization': 'Bearer ' + key})
        if authenticated in (401, 403):
            return 'RESTART_REQUIRED'
        return 'READY' if authenticated == 200 else 'STARTING'
    except (OSError, http.client.HTTPException):
        return 'STARTING'


def identity(pid):
    proc = Path('/proc') / str(pid)
    try:
        return {'pid': pid, 'created_ticks': (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19],
                'command': (proc / 'cmdline').read_bytes().decode().split('\0')[:-1],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except FileNotFoundError:
        return None


def watch(state, instance):
    """Reap an abandoned temporary instance, even if all its clients crashed."""
    record = state/'process.json'
    while True:
        time.sleep(3)
        with (state/'manage.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not record.exists():
                return
            saved = json.loads(record.read_text())
            if saved.get('instance') != instance or saved.get('persistent'):
                return
            if identity(saved['pid']) != saved['identity']:
                return
            if not leases.clients(saved, identity):
                manage(argparse.Namespace(action='stop', owner=None, port=PORT), state, '')
                return


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['start', 'status', 'stop', 'watch'])
    parser.add_argument('--owner')
    args = parser.parse_args()
    args.port = PORT
    if not 1 <= args.port <= 65535 or Path(sys.prefix).resolve() != (RUNTIME / 'venv').resolve():
        raise SystemExit('Invalid port or inference environment')
    if RUNTIME.resolve() != RUNTIME or RUNTIME.stat().st_uid != os.getuid():
        raise SystemExit('Unexpected inference directory owner or location')
    if args.action == 'start':
        RUNTIME.chmod(0o700)
    state = RUNTIME / 'state'
    state.mkdir(parents=True, exist_ok=True)
    if args.action == 'watch':
        return watch(state, args.owner)
    with (state / 'manage.lock').open('a') as lock:
        deadline = time.monotonic() + (40 if args.owner else 2)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise SystemExit('另一个实验或管理命令正在运行，请等待其结束。')
                time.sleep(.1)
        key = local_secret('inference', create=args.action == 'start') if args.action != 'stop' else ''
        manage(args, state, key)


def manage(args, state, key):
    record = state / 'process.json'
    saved = json.loads(record.read_text()) if record.exists() else None
    current = identity(saved['pid']) if saved else None
    if current and current['boot_id'] != saved['identity']['boot_id']:
        current = None  # PIDs from an earlier WSL boot are never ours.
    live = current is not None and current == saved['identity'] and bool(current['command'])
    if current is not None and current['command'] and not live:
        raise SystemExit('PROCESS_IDENTITY_MISMATCH: refusing to manage this PID')
    if live:
        if args.action == 'stop':
            if leases.refresh(record, saved, args, identity):
                print(json.dumps({'status': 'REUSED', 'port': saved['port']}))
                return
            if os.getpgid(saved['pid']) != saved['pid']:
                raise SystemExit('PROCESS_GROUP_MISMATCH')
            # The API server signals and joins its own workers. Do not also
            # deliver a second, independent termination signal to the group.
            os.kill(saved['pid'], signal.SIGTERM)
            for _ in range(150):
                remaining = identity(saved['pid'])
                if remaining is None or not remaining['command']:
                    break
                time.sleep(0.1)
            else:
                raise SystemExit('Graceful shutdown still pending; no unrelated process was killed')
            record.unlink(missing_ok=True)
            print(json.dumps({'status': 'STOPPED', 'port': saved['port']}))
        else:
            state = 'RESTART_REQUIRED'
            contract = stream_contract()
            if (key and saved.get('authenticated') is True and saved['port'] == args.port
                    and ('contract' not in saved or saved['contract'] == contract)
                    and saved.get('speech_policy') == POLICY
                    and '--allowed-origins' in current['command']):
                state = readiness(saved['port'], key)
            if state == 'RESTART_REQUIRED' and args.action == 'start':
                raise SystemExit('INFERENCE_RESTART_REQUIRED: stop the previous dedicated process before restarting')
            if state != 'RESTART_REQUIRED':
                leases.refresh(record, saved, args, identity)
            print(json.dumps({'status': state, 'pid': saved['pid'], 'persistent': saved.get('persistent'),
                              'clients': len(saved.get('leases', {})),
                              'port': saved['port'], 'upstream_reachable': state == 'READY'}))
        return
    if args.action != 'start':
        print(json.dumps({'status': 'STOPPED'}))
        return
    if not key:
        raise SystemExit('INFERENCE_CREDENTIAL_REQUIRED')
    with socket.socket() as probe:
        # Match asyncio's Linux listener semantics after a graceful restart:
        # completed HTTP requests can still have this port in TIME_WAIT.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
        probe.listen(1)
    model = MODEL
    contract = stream_contract()
    ownership = leases.new_record(args.owner, identity)
    for name, version in {'vllm':'0.26.0', 'vllm-omni':'0.26.0', 'voxcpm':'2.0.3'}.items():
        if importlib.metadata.version(name) != version:
            raise SystemExit('INFERENCE_VERSION_MISMATCH: ' + name)
    verify_model(model, approved_files(ROOT))
    subprocess.run([sys.executable, str(ROOT / 'scripts/voxcpm2/patch_runtime.py')], check=True)
    for name in ('tmp', 'cache', 'speakers', 'storage'):
        (RUNTIME / name).mkdir(exist_ok=True)
    # ZeroMQ sockets and compiler caches must live on native Linux storage.
    environment = dict(os.environ, PYTHONNOUSERSITE='1', PIP_USER='false',
        PYTHONPATH=str(ROOT / 'vendor/VoxCPM') + ':' + str(ROOT),
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
        VLLM_DO_NOT_TRACK='1', NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1',
        HF_HOME=str(RUNTIME / 'hf'), XDG_CACHE_HOME=str(RUNTIME / 'cache'),
        VLLM_USE_FLASHINFER_SAMPLER='0', CUDA_MODULE_LOADING='LAZY',
        VLLM_CACHE_ROOT=str(RUNTIME / 'cache/vllm'), TORCHINDUCTOR_CACHE_DIR=str(RUNTIME / 'cache/torch'),
        TRITON_CACHE_DIR=str(RUNTIME / 'cache/triton'), NUMBA_CACHE_DIR=str(RUNTIME / 'cache/numba'),
        TMPDIR=str(RUNTIME / 'tmp'), VLLM_OMNI_SERVER_STORAGE__PATH=str(RUNTIME / 'storage'),
        SPEAKER_SAMPLES_DIR=str(RUNTIME / 'speakers'), VLLM_LOGGING_LEVEL='WARNING', VLLM_API_KEY=key)
    command = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'serve', str(model), '--omni',
               '--served-model-name', 'openbmb/VoxCPM2', '--host', '127.0.0.1', '--port', str(args.port),
               '--allowed-origins', '[]', '--disable-log-stats', '--deploy-config', str(ROOT / 'scripts/voxcpm2/deploy.yaml')]
    with (state / 'inference.log').open('ab') as log:
        process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True, cwd=str(ROOT))
    time.sleep(0.2)
    current = identity(process.pid)
    if not current or not current['command']:
        raise SystemExit('Inference failed to start; inspect the private runtime log')
    try:
        write_json(record, {**ownership, 'pid': process.pid, 'port': args.port, 'identity': current,
                            'authenticated': True, 'speech_policy': POLICY, 'contract': contract})
        if args.owner:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'watch', '--owner', ownership['instance']],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True, cwd=str(ROOT))
    except BaseException:
        process.terminate()
        raise
    print(json.dumps({'status': 'STARTING', 'pid': process.pid, 'port': args.port, 'created': True}))


if __name__ == '__main__':
    main()
