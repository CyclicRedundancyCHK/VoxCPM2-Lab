"""Install the locked inference stack, optionally from a local Python 3.12 venv."""
import argparse
import fcntl
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from scripts.voxcpm2.model_artifacts import REVISION, approved_files, install_model, verify_model

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path.home() / '.local/share/voxcpm2-lab'
LOCK = ROOT / 'requirements-tts-wsl.lock'


def package_status():
    pins = dict(line.split('==', 1) for line in LOCK.read_text().splitlines() if '==' in line)
    errors = []
    for name, version in pins.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = 'missing'
        if installed != version:
            errors.append(f'{name}=={version} (found {installed})')
    return pins, errors


def verify_packages():
    pins, errors = package_status()
    if errors:
        raise SystemExit('Package lock mismatch: ' + ', '.join(errors))
    return pins


def seed_packages(env):
    source = env.resolve() / 'lib/python3.12/site-packages'
    destination = Path(sysconfig.get_path('purelib')).resolve()
    if (not source.is_dir() or source.resolve() == destination or
            not destination.is_relative_to(RUNTIME / 'venv')):
        raise SystemExit('Invalid seed or target')
    for direct in source.glob('*.dist-info/direct_url.json'):
        if json.loads(direct.read_text()).get('dir_info', {}).get('editable'):
            raise SystemExit('Seed contains editable packages')
    if any(source.rglob('*.egg-link')) or any(p.is_symlink() for p in source.rglob('*')):
        raise SystemExit('Seed contains external links. Use the locked install.')
    # The migration source retained an obsolete metadata directory alongside pip 26.3.
    shutil.copytree(source, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', 'pip-26.2.1.dist-info'))
    package = destination / 'vllm_omni/entrypoints/openai'
    original = package / 'serving_speech_stream.py.voicebox-original'
    if original.exists():
        original.replace(package / 'serving_speech_stream.py')


def prepare_model(target, cache, entries):
    # A failed first copy in older releases may have left an empty directory.
    # Never implicitly replace files in a nonempty installation.
    if cache is not None or not target.exists() or (target.is_dir() and not any(target.iterdir())):
        source = cache or Path.home() / '.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots' / REVISION
        missing = [name for name in entries if not (source / name).is_file()]
        if missing:
            raise SystemExit(
                f'模型缓存不完整：{source}\n缺少 {", ".join(missing)}。\n'
                f'请按 README 下载 openbmb/VoxCPM2（{REVISION}），'
                '或用 setup --model-cache 指定包含这些文件的目录。'
            )
        install_model(source, target, entries)
    verify_model(target, entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed-env', type=Path, help='optional clean Python 3.12 venv with locked dependencies')
    parser.add_argument('--model-cache', type=Path, help='directory containing the revision in the manifest')
    args = parser.parse_args()
    if (RUNTIME.resolve() != RUNTIME or Path(sys.prefix).resolve() != RUNTIME / 'venv'
            or sys.version_info[:2] != (3, 12)):
        raise SystemExit('Only run setup inside the dedicated lab environment')
    state = RUNTIME / 'state'
    state.mkdir(parents=True, exist_ok=True)
    target = ROOT / 'models/VoxCPM2'
    entries = approved_files(ROOT)
    with (state / 'manage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_model(target, args.model_cache, entries)
        receipt = state / 'packages-ready.json'
        # A receipt can outlive a deleted venv or a changed lock. Recheck the
        # active prefix against every pin; the receipt is only an output.
        _, errors = package_status()
        if errors or importlib.util.find_spec('pip') is None:
            if args.seed_env:
                seed_packages(args.seed_env)
            else:
                subprocess.run([sys.executable, '-m', 'ensurepip'], check=True)
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--extra-index-url',
                                'https://download.pytorch.org/whl/cu130', '-r', str(LOCK)], check=True)
        pins = verify_packages()
        subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts/voxcpm2/patch_runtime.py')], check=True)
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze', '--all'], text=True)
        (state / 'installed-packages.txt').write_text(freeze)
        staged = receipt.with_suffix('.tmp')
        staged.write_text(json.dumps(pins, indent=2))
        staged.replace(receipt)
    print(json.dumps({'status': 'READY', 'runtime': str(RUNTIME), 'model_revision': REVISION,
                      'packages': len(pins), 'model_bytes': sum(f['bytes'] for f in entries.values())}))


if __name__ == '__main__':
    main()
