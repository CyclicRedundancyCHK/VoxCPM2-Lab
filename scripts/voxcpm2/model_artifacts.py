"""Verify offline model artifacts against the reviewed release manifest."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


REVISION = 'bffb3df5a29440629464e5e839f4d214c8714c3d'
ARTIFACTS = {
    'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'tokenization_voxcpm2.py', 'audiovae.pth', 'model.safetensors', 'README.md',
}


def approved_files(root):
    manifest = json.loads((root / 'docs/voxcpm2-model-manifest.json').read_text(encoding='utf-8'))
    if (manifest['model'] != 'openbmb/VoxCPM2' or manifest['revision'] != REVISION
            or set(manifest['files']) != ARTIFACTS):
        raise ValueError('Invalid VoxCPM2 release manifest')
    return manifest['files']


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected['bytes']:
        return False
    # Read large NTFS files directly on Windows when WSL interop is present.
    # Still hash the full contents on every load. Never rely on a timestamp cache.
    if expected['bytes'] >= 64 * 1024**2 and path.resolve().is_relative_to('/mnt'):
        digest = windows_sha256(path)
        if digest is not None:
            return digest == expected['sha256']
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == expected['sha256']


def windows_sha256(path):
    tool = '/mnt/c/Windows/System32/certutil.exe'
    try:
        winpath = subprocess.check_output(['wslpath', '-w', str(path.resolve())], text=True,
                                          stderr=subprocess.DEVNULL).strip()
        result = subprocess.check_output([tool, '-hashfile', winpath, 'SHA256'],
                                         stderr=subprocess.DEVNULL, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    hashes = [item for item in result.split() if re.fullmatch(rb'[0-9a-fA-F]{64}', item)]
    return hashes[0].decode('ascii').lower() if len(hashes) == 1 else None


def check_directory(target, files):
    if target.is_symlink() or any(p.name not in files or p.is_symlink() for p in target.iterdir()):
        raise ValueError('Unexpected files in the installed VoxCPM2 model')


def verify_model(target, files):
    check_directory(target, files)
    for name, expected in files.items():
        if not matches(target / name, expected):
            raise ValueError('MODEL_CHECKSUM_MISMATCH: ' + name)


def install_model(source, target, files):
    target.mkdir(parents=True, exist_ok=True)
    check_directory(target, files)
    with TemporaryDirectory(dir=target.parent) as scratch:
        staging = Path(scratch)
        for name, expected in files.items():
            if not matches(source / name, expected):
                raise ValueError('MODEL_CHECKSUM_MISMATCH: ' + name)
            if not matches(target / name, expected):
                shutil.copyfile(source / name, staging / name)
                if not matches(staging / name, expected):
                    raise ValueError('MODEL_COPY_MISMATCH: ' + name)
        for staged in staging.iterdir():
            staged.replace(target / staged.name)
